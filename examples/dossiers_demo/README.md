# Dossiers de démonstration (fictifs)

Chaque dossier contient les 4 pièces du pack produit auto. Dans l'application, déposer les 4 fichiers
et choisir pour chacun son type (relevé d'information, carte grise, permis, devis/conditions).

| Dossier | Ce que le client déclare dans le formulaire | Ce que les pièces montrent | Comportement attendu |
|---|---|---|---|
| 1_dossier_conforme | 40 ans, bonus-malus 68, véhicule 6 ans, 5 CV, essence, zone C | conforme | recommandation du modèle, prime calculée |
| 2_malus_sous_declare | 24 ans, **bonus-malus 50**, véhicule 7 ans, **8 CV**, essence, zone D | CRM **1,25**, **11 CV**, 2 sinistres responsables en 2025 | écarts matériels → revue humaine ; risque recalculé sur les valeurs vérifiées ; surprime |
| 3_resiliation_fausse_declaration | 47 ans, bonus-malus 90, véhicule 10 ans, 6 CV, diesel, zone B | résiliation pour **fausse déclaration** ; véhicule **non assuré** au fichier AGIRA (fixture) | refus proposé → transmis obligatoirement à un humain |
