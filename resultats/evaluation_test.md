| Variante | nDCG@5 | MRR@10 | Recall@30 |
|---|---|---|---|
| sans reranker (RRF) | 0.353 | 0.319 | 0.625 |
| reranker d'origine | 0.447 | 0.416 | 0.625 |
| reranker adapté | 0.437 | 0.404 | 0.625 |

160 questions (test), 7 documents jamais vus à l'entraînement : desmi_nslv_nslh_fr, goulds_3196_i_frame_en, goulds_ag_flo_en, ingersoll_rand_p1iu_a9_en, king_canada_kc_4620a_fr, porter_cable_c6110_fr, wilo_vertical_turbine_en.

Calculé sur Google Colab (GPU T4) le 11/12/2026 : reranker adapté entraîné 3 époques, passages de 512 jetons, lot de 32 ; index de 5 160 passages ; figures décrites par qwen2.5vl:7b.
Résultats précédents sur la RTX 3050 (256 jetons, 2 époques) : 0.362 / 0.449 / 0.421 en nDCG@5.
