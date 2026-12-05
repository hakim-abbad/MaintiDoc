"""Lecture générique des manuels du corpus (data/corpus) : texte, tableaux, figures.

Différence avec indexer.py (partie I) : indexer.py était taillé pour la mise en page
de l'article « Attention Is All You Need » (légendes « Table N: », filets horizontaux).
Les manuels de maintenance ont des mises en page très variées ; ce module n'utilise
donc que des règles générales de PyMuPDF :

- texte : blocs de texte de chaque page, hors zones de tableaux ;
- tableaux : page.find_tables(), converti en Markdown (lisible par le LLM) ;
- figures : images assez grandes, enregistrées en PNG avec le texte voisin ;
- OCR : si une page n'a presque pas de texte (scan), on tente Tesseract.

Chaque fragment garde sa page : c'est ce qui permet de citer « fichier, page » dans
la réponse, exigence centrale du cahier des charges (réponses vérifiables).
"""
import csv
import hashlib
import json
import logging
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
EXTRAITS = ROOT / "extraits" / "corpus"

TAILLE = 800          # caractères par fragment : ~150-200 mots, assez pour une procédure courte
CHEVAUCHEMENT = 120   # répété d'un fragment au suivant pour ne pas couper une idée en deux
MIN_CARACTERES_PAGE = 50  # en dessous, la page est probablement scannée : on tente l'OCR
MIN_COTE_FIGURE = 120     # en points PDF (~4 cm) : ignore logos, pictogrammes, puces
ROLES_PAR_DEFAUT = ["technicien"]
# À incrémenter quand les règles d'extraction changent : le cache est alors ignoré.
VERSION_EXTRACTION = 1  # liste et non chaîne : on pourra restreindre plus tard

# Identifiants stables : un même fragment garde le même id à chaque indexation,
# ce qui rend l'indexation idempotente (on remplace au lieu de dupliquer).
ESPACE_IDS = uuid.UUID("6f1e2b3c-4d5a-4e6f-8a9b-0c1d2e3f4a5b")

log = logging.getLogger("maintidoc.ingestion")


@dataclass
class Fragment:
    texte: str
    metadata: dict = field(default_factory=dict)

    @property
    def id(self):
        m = self.metadata
        return str(uuid.uuid5(ESPACE_IDS, f"{m['doc_id']}:{m['page']}:{m['type']}:{m['numero']}"))


def lire_sources(corpus=CORPUS):
    """sources.csv décrit chaque document : c'est la source des métadonnées métier."""
    with (corpus / "sources.csv").open(encoding="utf-8") as f:
        return {ligne["fichier"]: ligne for ligne in csv.DictReader(f)}


def metadonnees_document(fichier, source):
    """Métadonnées communes à tous les fragments d'un document.

    famille reprend le nom du dossier (pompes / compresseurs) pour servir de filtre ;
    version est la date de téléchargement : elle dit quelle édition du manuel on cite ;
    acces liste les rôles autorisés, le filtre est appliqué par Qdrant, pas par le prompt.
    """
    return dict(
        doc_id=Path(fichier).stem,
        fichier=fichier,
        famille=Path(fichier).parent.name,
        fabricant=source["fabricant"],
        modele=source["modele"],
        langue=source["langue"],
        version=source["telecharge_le"],
        acces=list(ROLES_PAR_DEFAUT),
    )


def nettoyer(texte):
    texte = texte.replace("­", "")                 # tirets conditionnels invisibles
    texte = re.sub(r"[ \t ]+", " ", texte)
    texte = re.sub(r"\.{4,}", "...", texte)             # points de conduite des sommaires
    texte = re.sub(r"\n\s*\n+", "\n\n", texte)
    return texte.strip()


def decouper(texte, taille=TAILLE, chevauchement=CHEVAUCHEMENT):
    """Découpe un texte en fragments d'environ `taille` caractères.

    On coupe de préférence entre paragraphes, puis entre phrases, et seulement en
    dernier recours au milieu d'une phrase : un fragment cohérent s'encode mieux.
    Chaque fragment reprend la fin du précédent (chevauchement) pour qu'une consigne
    située à la frontière reste trouvable dans au moins un fragment.
    """
    texte = nettoyer(texte)
    if not texte:
        return []
    morceaux = []
    for paragraphe in texte.split("\n\n"):
        if len(paragraphe) <= taille:
            morceaux.append(paragraphe)
            continue
        for phrase in re.split(r"(?<=[.!?;:])\s+", paragraphe):
            while len(phrase) > taille:              # phrase trop longue (liste, tableau aplati)
                coupure = phrase.rfind(" ", 0, taille)
                coupure = coupure if coupure > taille // 2 else taille
                morceaux.append(phrase[:coupure])
                phrase = phrase[coupure:].strip()
            if phrase:
                morceaux.append(phrase)

    fragments, courant = [], ""
    for morceau in morceaux:
        separateur = "\n" if courant else ""
        if len(courant) + len(separateur) + len(morceau) <= taille:
            courant += separateur + morceau
            continue
        fragments.append(courant)
        reprise = courant[-chevauchement:]
        espace = reprise.find(" ")
        reprise = reprise[espace + 1:] if 0 <= espace < len(reprise) - 1 else reprise
        courant = (reprise + "\n" + morceau) if len(reprise) + 1 + len(morceau) <= taille else morceau
    if courant:
        fragments.append(courant)
    return [f for f in fragments if f.strip()]


class OCR:
    """OCR facultatif : sans Tesseract installé, on journalise une fois et on continue."""
    disponible = True

    @classmethod
    def lire(cls, page):
        if not cls.disponible:
            return ""
        try:
            tp = page.get_textpage_ocr(language="fra+eng", dpi=200, full=True)
            return page.get_text(textpage=tp)
        except (RuntimeError, ValueError, OSError) as exc:
            cls.disponible = False
            log.warning("OCR indisponible (Tesseract absent ?) : %s. Pages scannées ignorées.", exc)
            return ""


def images_repetees(doc):
    """Images présentes sur plusieurs pages : logos et en-têtes, pas des figures utiles."""
    compte = Counter()
    for page in doc:
        compte.update({img[0] for img in page.get_images(full=True)})
    return {xref for xref, n in compte.items() if n > 2}


def texte_voisin(page, rect, marge=40):
    """Texte juste au-dessus et au-dessous d'une image : sert de légende approximative."""
    zone = pymupdf.Rect(rect.x0 - marge, rect.y0 - marge, rect.x1 + marge, rect.y1 + marge) & page.rect
    return " ".join(page.get_text(clip=zone).split())[:400]


def extraire_page(page, base, repetees, dossier_figures):
    fragments = []

    # 1. Tableaux : extraits en Markdown pour garder lignes et colonnes (couples de
    #    serrage, jeux, intervalles d'entretien sont souvent dans des tableaux).
    zones_tableaux = []
    try:
        tableaux = page.find_tables().tables
    except (RuntimeError, ValueError):
        tableaux = []
    for n, tableau in enumerate(tableaux, 1):
        try:
            markdown = tableau.to_markdown().strip()
        except (RuntimeError, ValueError, IndexError):
            continue
        # Une « table » d'une seule ligne ou colonne est souvent un cadre décoratif.
        if tableau.row_count < 2 or tableau.col_count < 2 or len(markdown) < 40:
            continue
        zones_tableaux.append(pymupdf.Rect(tableau.bbox))
        for i, morceau in enumerate(decouper(markdown, taille=TAILLE * 2, chevauchement=0), 1):
            fragments.append(Fragment(morceau, dict(base, type="tableau", numero=f"t{n}-{i}")))

    # 2. Texte hors tableaux (sinon le même contenu serait indexé deux fois).
    blocs = [b for b in page.get_text("blocks", sort=True)
             if b[6] == 0 and not any(z.intersects(pymupdf.Rect(b[:4])) for z in zones_tableaux)]
    texte = "\n\n".join(b[4].strip() for b in blocs if b[4].strip())
    if len(texte.strip()) < MIN_CARACTERES_PAGE:
        texte_ocr = OCR.lire(page)
        if texte_ocr.strip():
            texte, base = texte_ocr, dict(base, ocr=True)
    for i, morceau in enumerate(decouper(texte), 1):
        fragments.append(Fragment(morceau, dict(base, type="texte", numero=f"x{i}")))

    # 3. Figures : grandes images non répétées, enregistrées pour l'affichage et pour
    #    le traitement visuel de la partie 2 (CLIP, modèle vision).
    vues = set()
    for n, info in enumerate(page.get_image_info(xrefs=True), 1):
        rect = pymupdf.Rect(info["bbox"]) & page.rect
        if info.get("xref") in repetees or rect.width < MIN_COTE_FIGURE or rect.height < MIN_COTE_FIGURE:
            continue
        cle = tuple(round(v) for v in rect)
        if cle in vues:
            continue
        vues.add(cle)
        dossier_figures.mkdir(parents=True, exist_ok=True)
        png = dossier_figures / f"p{base['page']:03d}-f{n}.png"
        if not png.exists():
            page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect).save(png)
        legende = texte_voisin(page, rect)
        description = (f"Figure page {base['page']} du manuel {base['fabricant']} {base['modele']}. "
                       f"Texte autour de la figure : {legende}")
        fragments.append(Fragment(description, dict(base, type="figure", numero=f"f{n}",
                                                     image=png.relative_to(ROOT).as_posix())))
    return fragments


def extraire_document(chemin, meta_doc, cache=True):
    """Fragments d'un PDF, avec cache disque.

    L'extraction (surtout find_tables) prend 20 minutes pour le corpus ; le résultat
    est mis en cache à côté des figures, indexé par l'empreinte du PDF et la version
    des règles d'extraction. Réindexer (nouveau modèle, nouveau vecteur) devient rapide.
    """
    dossier_figures = EXTRAITS / meta_doc["doc_id"]
    fichier_cache = dossier_figures / "fragments.json"
    cle = dict(sha256=empreinte(chemin), version=VERSION_EXTRACTION)
    if cache and fichier_cache.exists():
        contenu = json.loads(fichier_cache.read_text(encoding="utf-8"))
        if contenu.get("cle") == cle:
            # Les métadonnées métier viennent de sources.csv : on les réapplique pour
            # qu'une correction du CSV (fabricant, accès...) soit prise en compte.
            return [Fragment(f["texte"], dict(f["metadata"], **meta_doc)) for f in contenu["fragments"]]
    fragments = []
    with pymupdf.open(chemin) as doc:
        repetees = images_repetees(doc)
        for page in doc:
            base = dict(meta_doc, page=page.number + 1)
            fragments.extend(extraire_page(page, base, repetees, dossier_figures))
    if cache:
        dossier_figures.mkdir(parents=True, exist_ok=True)
        fichier_cache.write_text(json.dumps(dict(cle=cle, fragments=[
            dict(texte=f.texte, metadata=f.metadata) for f in fragments]), ensure_ascii=False), encoding="utf-8")
    return fragments


def texte_a_encoder(fragment):
    """Texte réellement vectorisé : le fragment précédé de son contexte documentaire.

    Un fragment comme « Serrer à 40 N·m » ne dit pas de quelle pompe il parle ;
    préfixer fabricant, modèle et famille permet de retrouver la bonne page quand
    la question cite le modèle (« Goulds 3196 »). Le texte affiché reste le fragment seul.
    """
    m = fragment.metadata
    entete = f"{m['fabricant']} {m['modele']} ({m['famille']}, {m['type']}, page {m['page']})"
    return f"{entete.replace('_', ' ')}\n{fragment.texte}"


def empreinte(chemin):
    return hashlib.sha256(Path(chemin).read_bytes()).hexdigest()


def documents(corpus=CORPUS):
    """Itère sur (chemin, métadonnées) pour chaque PDF listé dans sources.csv et présent."""
    for fichier, source in lire_sources(corpus).items():
        chemin = corpus / fichier
        if chemin.exists():
            yield chemin, metadonnees_document(fichier, source)
        else:
            log.warning("%s absent : lancez scripts/telecharger_corpus.py", fichier)
