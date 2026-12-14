# Recommandation de films — TP1 MLOps

Premier pipeline MLOps utilisant MovieLens 1M.
Le modèle prédit la note d'un film avec la moyenne de ses notes
dans les données d'entraînement.

## Pipeline

1. `src/data/load_data.py` : chargement, nettoyage et normalisation.
2. `src/models/train.py` : calcul des moyennes, évaluation et suivi MLflow.
3. `configs/config.yaml` : paramètres du projet.

Les données originales sont dans `data/raw/`.
Les données nettoyées sont dans `data/processed/`.

## Installation sous Ubuntu / WSL

Depuis la racine du projet :

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## Télécharger les données

Source : https://grouplens.org/datasets/movielens/1m/

```bash
wget -O data/raw/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
python -m zipfile -e data/raw/ml-1m.zip data/raw/
```

## Exécuter le pipeline

```bash
python src/data/load_data.py
export MLFLOW_TRACKING_URI="sqlite:///$PWD/mlflow.db"
python src/models/train.py
```

## Résultats

- Modèle sauvegardé : `models/recommender.pkl`.
- Métrique sauvegardée : `models/metrics.json`.
- Expérience MLflow : `recommender-baseline`.
- RMSE observée : environ 0.1965 sur les notes normalisées.
