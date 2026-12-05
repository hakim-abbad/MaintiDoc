"""Interface Streamlit de MaintiDoc : client de l'API FastAPI.

Lancer d'abord l'API (voir scripts/api.py), puis :
    .\\.venv\\Scripts\\python.exe -m streamlit run scripts/app.py

Pourquoi passer par l'API au lieu d'appeler directement Qdrant et Ollama ?
Les droits (rôle), la recherche et la génération sont appliqués à un seul endroit,
côté serveur : l'interface ne fait qu'afficher. Le futur bot Telegram/Discord
réutilisera exactement les mêmes routes.
"""
import os

import httpx
import streamlit as st

API = os.getenv("MAINTIDOC_API", "http://127.0.0.1:8000")
BADGES = {"haute": "🟢 confiance haute", "moyenne": "🟠 confiance moyenne", "faible": "🔴 confiance faible"}


def appeler(route, **kwargs):
    with httpx.Client(base_url=API, timeout=600, trust_env=False) as client:
        reponse = client.post(route, **kwargs)
    if reponse.status_code >= 400:
        detail = reponse.json().get("detail", reponse.text) if reponse.headers.get(
            "content-type", "").startswith("application/json") else reponse.text
        raise RuntimeError(f"{reponse.status_code} : {detail}")
    return reponse.json()


def afficher_reponse(resultat):
    if resultat["besoin_clarification"]:
        st.warning("Précision nécessaire : " + resultat["question_clarification"])
    else:
        st.caption(BADGES[resultat["confiance"]])
        st.markdown(resultat["reponse"])
    analyse = resultat.get("analyse_photo")
    if analyse:
        with st.expander("Ce que le modèle vision voit sur la photo"):
            st.write(analyse["description"])
            if analyse.get("equipement"):
                st.write("Équipement : " + analyse["equipement"])
            for voyant in analyse.get("voyants", []):
                st.write(f"Voyant {voyant['couleur']} : {voyant['etat']} {voyant.get('libelle', '')}")
            if analyse.get("textes_lus"):
                st.write("Inscriptions lues : " + " · ".join(analyse["textes_lus"]))
    if resultat["sources"]:
        st.subheader("Sources")
        for s in resultat["sources"]:
            with st.expander(f"{s['fichier']} — page {s['page']} ({s['type']})"):
                if s.get("image"):
                    st.image(f"{API}/{s['image']}")
                st.text(s["extrait"])


st.set_page_config(page_title="MaintiDoc", page_icon=":material/build:", layout="wide")
st.title("MaintiDoc")
st.write("Questions sur les manuels de pompes et de compresseurs, avec photo de terrain si besoin.")

with st.sidebar:
    famille = st.selectbox("Famille d'équipement", ["toutes", "pompes", "compresseurs"])
    role = st.selectbox("Rôle", ["technicien", "responsable"])
    try:
        etat = httpx.get(f"{API}/sante", timeout=5, trust_env=False).json()
        st.success(f"API joignable : {etat['qdrant']} fragments indexés") if etat["ok"] else st.error(str(etat))
    except httpx.HTTPError:
        st.error(f"API injoignable sur {API}. Lancez uvicorn (voir README).")
famille = None if famille == "toutes" else famille

onglet_question, onglet_figures = st.tabs(["Question", "Recherche de figures"])

with onglet_question:
    with st.form("question"):
        question = st.text_area("Votre question", max_chars=1500,
                                placeholder="Ex. : Comment purger le réservoir d'un compresseur à piston ?")
        photo = st.file_uploader("Photo de terrain (facultative)", type=["png", "jpg", "jpeg", "webp"])
        envoyer = st.form_submit_button("Rechercher la réponse", type="primary")
    if envoyer:
        if len(question.strip()) < 3:
            st.warning("Saisissez une question.")
        else:
            try:
                with st.spinner("Analyse de la photo, recherche et rédaction…" if photo else "Recherche et rédaction…"):
                    if photo:
                        donnees = {"question": question, "role": role, **({"famille": famille} if famille else {})}
                        resultat = appeler("/question/photo", data=donnees,
                                           files={"photo": (photo.name, photo.getvalue(), photo.type)})
                    else:
                        resultat = appeler("/question", json=dict(question=question, famille=famille, role=role))
                st.session_state.resultat = resultat
            except (RuntimeError, httpx.HTTPError) as exc:
                st.error(f"Échec de la requête : {exc}")
    if "resultat" in st.session_state:
        afficher_reponse(st.session_state.resultat)

with onglet_figures:
    with st.form("figures"):
        texte = st.text_input("Décrivez la figure (français ou anglais)", placeholder="vue éclatée de la garniture mécanique")
        photo_figure = st.file_uploader("ou comparez une photo", type=["png", "jpg", "jpeg", "webp"], key="photo_figure")
        chercher = st.form_submit_button("Chercher les figures")
    if chercher:
        donnees = {"role": role, **({"texte": texte} if texte.strip() else {}), **({"famille": famille} if famille else {})}
        fichiers = {"photo": (photo_figure.name, photo_figure.getvalue(), photo_figure.type)} if photo_figure else None
        try:
            figures = appeler("/figures", data=donnees, files=fichiers)
        except (RuntimeError, httpx.HTTPError) as exc:
            st.error(f"Échec de la requête : {exc}")
            figures = []
        colonnes = st.columns(3)
        for i, f in enumerate(figures):
            with colonnes[i % 3]:
                st.image(f"{API}/{f['image']}", caption=f"{f['fichier']} p.{f['page']}")
                st.caption(f["description"][:200])
