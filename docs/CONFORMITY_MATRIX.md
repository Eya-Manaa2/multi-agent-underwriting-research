# Matrice exigences → fonctions (hypothèse H5)

> Prototype académique. Cette matrice relie des exigences de référence aux mécanismes **présents dans le code** et aux preuves **mesurées** dans `experiments/final/results/`. Ce n'est ni un avis juridique ni une déclaration de conformité.

## 1. Qualification du système au regard de l'AI Act

- L'annexe III, point 5(c), du règlement (UE) 2024/1689 classe comme **à haut risque** les systèmes d'IA destinés à l'évaluation des risques et à la tarification des personnes physiques **en assurance vie et santé**.
- **L'assurance automobile n'est pas citée** dans ce point. Le prototype actuel (RC auto, freMTPL2) ne relève donc pas, en l'état, de cette catégorie. Les obligations ci-dessous sont appliquées **volontairement**, comme bonnes pratiques.
- **Conséquence pour l'extension (page 11 de la soutenance)** : une deuxième branche **santé ou vie** ferait passer le système dans le régime à haut risque. Il faudrait alors un système de gestion des risques, une gouvernance des données, une documentation technique, une journalisation, un contrôle humain et une évaluation de conformité, plus une analyse d'impact sur les droits fondamentaux pour certains déployeurs.
- Le RGPD s'applique dès que des données personnelles réelles sont traitées. Son article 22 encadre les décisions **fondées exclusivement** sur un traitement automatisé et produisant des effets juridiques ou similaires.
- En droit de l'UE, le sexe ne peut plus servir de facteur de tarification individuelle (CJUE, *Test-Achats*, C-236/09, 2011). freMTPL2 ne contient pas cette variable.

## 2. Matrice

| # | Exigence (référence) | Mécanisme dans le prototype | Fichier(s) | Preuve mesurée / test | Statut |
|---|---|---|---|---|---|
| E1 | Contrôle humain effectif (AI Act art. 14 ; RGPD art. 22) | Mode `human_in_the_loop` par défaut ; tout refus est converti en revue humaine ; file de revue avec motif et override | `agents/decision_agent_enhanced.py`, `streamlit/app.py`, `api/app.py` | Scénario S5 (aucun refus automatique en mode pilote) ; `refus transmis à un humain` dans `benchmark.json` | Implémenté, mesuré |
| E2 | Pas de décision sur un dossier incomplet ou illisible (gouvernance des données, art. 10) | Checklist produit versionnée ; pièce manquante → `Request_More_Info` ; pièce illisible → revue humaine | `products/auto/rules.py`, `utils/document_bundle.py`, `agents/decision_agent_enhanced.py` | Scénarios S3, S4 | Implémenté (corrigé en phase finale), mesuré |
| E3 | Respect du périmètre d'usage prévu (art. 13, notice d'utilisation) | Classification du périmètre du document ; pièce hors auto (santé) → escalade, jamais envoyée au LLM | `agents/document_agent.py` | Scénario S2 ; `tests/test_core.py` | Implémenté, mesuré |
| E4 | Robustesse et cybersécurité (art. 15) | Validation stricte à l'entrée, sans imputation ; injection d'instructions sans effet ; LLM optionnel qui ne décide jamais ; échec en mode fermé si une source est invalide | `agents/intake_agent.py`, `connectors/*`, `agents/llm_document_agent.py` | Scénario S6 ; `experiments/robustness/results/robustness.json` | Implémenté, mesuré |
| E5 | Transparence et explication (art. 13 ; RGPD art. 13-15 et 22) | Contributions SHAP exactes par variable ; contrefactuel bonus-malus ; explications client / régulateur / auditeur | `agents/risk_agent.py`, `agents/explanation_agent.py` | `explainability.json` : fidélité ≈ 1e-15, stabilité, couverture du contrefactuel | Implémenté, mesuré (sans évaluation humaine) |
| E6 | Journalisation et traçabilité (art. 12) | Audit append-only en SQLite avec chaîne de hachage vérifiable ; export JSON ; provenance et empreintes des sources | `utils/case_store.py`, `orchestrator/underwriting_report.py` | `tests/test_pilot_store.py` (détection d'altération) | Implémenté, testé |
| E7 | Non-discrimination (Charte UE art. 21 ; directive 2004/113/CE) | Agent Équité (signalement individuel) ; analyse par groupe : taux de signalement, TPR/FPR par rapport au sinistre observé, calibration par groupe | `agents/fairness_agent.py`, `experiments/final/group_fairness.py` | `group_fairness.json` | Mesuré ; aucune validation juridique |
| E8 | Exactitude déclarée, avec son incertitude (art. 15) | Métriques avec IC à 95 % ; calibration probabiliste ; incertitude par entropie + ensemble bootstrap | `experiments/final/*` | `benchmark.json`, `uncertainty_ensemble.json` | Mesuré |
| E9 | Contrôle d'accès | RBAC par capacités (souscripteur / manager / conformité / admin), jeton Bearer côté API | `utils/case_store.py`, `api/app.py` | `tests/test_api.py` | Implémenté (sans MFA ni SSO) |
| E10 | Minimisation et protection des données (RGPD art. 5 et 35) | Texte extrait non conservé dans l'état final ; LLM opt-in avec avertissement sur les données personnelles ; brouillon de DPIA | `orchestrator/langgraph_orchestrator.py`, `docs/DPIA_DRAFT.md` | Revue de code | Partiel (DPIA non validée par un DPO) |
| E11 | Gestion des secrets | `.env` exclu par `.gitignore` ; jetons lus depuis l'environnement uniquement | `.gitignore`, `experiments/data/fetch_prudential.py` | Jeton Kaggle partagé révoqué puis régénéré (action manuelle) | À confirmer par l'équipe |

## 3. Limites assumées

- Aucune donnée personnelle réelle ni décision réelle d'assureur : les preuves portent sur le comportement du logiciel, pas sur sa conformité dans un déploiement.
- freMTPL2 ne contient pas de décisions d'acceptation ou de refus. Les mesures d'équité sont donc relatives au sinistre observé, pas à une décision.
- Restent hors périmètre : MFA/SSO, signature cryptographique du journal, politique de conservation, voies de recours, validation des seuils par un actuaire et évaluation humaine des explications.
