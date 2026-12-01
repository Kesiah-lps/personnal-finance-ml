# Personal finance & ML

Projet d'analyse de données sur un dataset synthétique de finance personnelle (32 424 personnes, 20 variables, relevés de 2021 à 2025) : éligibilité au prêt, score de crédit, épargne et segmentation selon le ratio dette/revenu.

## Structure

```
├── app.py                             # dashboard Streamlit + simulateur de prêt
├── personal_finance_ml.ipynb          # notebook 1 : analyse complète du dataset
├── 02_credit_scoring_simulated.ipynb  # notebook 2 : scoring sur un score de crédit simulé
├── src/
│   ├── finance_utils.py               # features, règles d'éligibilité, recommandations
│   └── make_figures.py                # export des figures
├── tests/                             # tests unitaires (pytest)
├── reports/figures/                   # figures exportées
├── data/synthetic_personal_finance_dataset.csv
└── requirements.txt
```

## Notebook 1 : analyse du dataset

1. Nettoyage et contrôles de cohérence entre colonnes
2. Analyse exploratoire, corrélations et tests d'indépendance
3. Feature engineering (reste à vivre, taux d'épargne, mois de dépenses couverts par l'épargne...)
4. Split temporel : train avant juillet 2024, test sur la dernière année
5. Modèles pour le score de crédit et pour `has_loan`, comparés à une baseline
6. Grille d'éligibilité avec des règles (score ≥ 620, DTI ≤ 0,43, reste à vivre positif)
7. Recommandations d'épargne (règle 50/30/20, épargne de précaution de 6 mois)
8. Segmentation des emprunteurs avec K-Means

**Résultats**

- Trois colonnes sont calculées à partir des autres : la mensualité (formule de prêt classique), le DTI (mensualité / revenu) et le ratio épargne/revenu. Le reste est généré indépendamment.
- Le score de crédit n'est pas prédictible : R² ≈ 0, AUC ≈ 0,50, test de permutation non significatif (p = 0,69).
- `has_loan` ne dépend pas du profil (AUC 0,50). En ajoutant le taux d'intérêt, connu seulement après l'octroi, l'AUC passe à 1,00 : c'est une fuite de données.
- Seulement 6,6 % des prêts existants respectent la grille d'éligibilité. La mensualité médiane représente 135 % du revenu.

![Grille d'éligibilité](reports/figures/eligibility.png)

- Épargne : 52 % des personnes peuvent investir leur surplus, 13 % doivent réduire leurs dépenses, 33 % sont en déficit (83 % des emprunteurs).

![Recommandations d'épargne](reports/figures/savings_recommendations.png)

- K-Means donne 4 groupes d'emprunteurs (silhouette 0,27), utiles comme niveaux de risque même s'il n'y a pas de vrais groupes dans les données.

## Notebook 2 : scoring sur une cible simulée

Comme le score du dataset est aléatoire, j'ai simulé un score qui dépend de l'endettement, de l'épargne, des dépenses, de l'âge et de l'emploi, puis entraîné des modèles dessus.

| Modèle | AUC test |
|---|---|
| Baseline | 0,50 |
| Régression logistique | 0,89 |
| Gradient boosting | 0,89 |

- L'importance par permutation retrouve les facteurs de la simulation (l'endettement en premier).
- Les deux modèles sont bien calibrés (Brier ≈ 0,13).
- Taux d'acceptation proches entre genres et régions (ratio min/max ≥ 0,87, au-dessus du seuil des 4/5).

## Dashboard

`app.py` : indicateurs filtrables par région, statut d'emploi et âge, et un simulateur qui calcule la mensualité, le DTI et le reste à vivre d'un prêt et vérifie s'il passe la grille d'éligibilité.

## Lancer le projet

```bash
pip install -r requirements.txt
jupyter lab                     # notebooks
python -m pytest                # tests
python -m src.make_figures      # régénérer les figures
streamlit run app.py            # dashboard interactif
```

## Limites

Les données sont synthétiques et la plupart des variables sont tirées au hasard. Le notebook 1 sert surtout à appliquer une méthode propre (vérifier les données, comparer à une baseline, éviter les fuites). Le notebook 2 montre ce qu'on obtient quand la cible a vraiment un lien avec le profil.

## Pistes

- Tester sur des données réelles (Lending Club, Home Credit)
- Adapter les seuils au cas français (taux d'effort 35 %, 25 ans max)
