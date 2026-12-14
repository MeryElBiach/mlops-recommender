import json
import logging
import os
import pickle

import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_config():
    with open("configs/config.yaml", encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def train(config):
    # 1. Charger les données nettoyées.
    df = pd.read_csv(config["data"]["processed_path"])

    seed = config["model"].get(
        "seed", config["data"]["random_seed"]
    )

    # 2. Séparer les données d'entraînement et de test.
    train_df, test_df = train_test_split(
        df,
        test_size=config["data"]["test_size"],
        random_state=seed
    )
    test_df = test_df.copy()

    logger.info(f"Entraînement : {len(train_df)} notes")
    logger.info(f"Test : {len(test_df)} notes")

    # 3. Apprendre la moyenne des notes de chaque film.
    movie_means = train_df.groupby(
        "movie_id"
    )["rating_normalized"].mean()

    # 4. Prédire les notes du jeu de test.
    test_df["predicted"] = (
        test_df["movie_id"].map(movie_means).fillna(0.5)
    )

    # 5. Mesurer l'erreur des prédictions.
    rmse = float(np.sqrt(mean_squared_error(
        test_df["rating_normalized"],
        test_df["predicted"]
    )))
    logger.info(f"RMSE : {rmse:.4f}")

    # 6. Sauvegarder le modèle et son score.
    os.makedirs("models", exist_ok=True)

    with open("models/recommender.pkl", "wb") as fichier:
        pickle.dump(movie_means, fichier)

    with open("models/metrics.json", "w", encoding="utf-8") as fichier:
        json.dump({"rmse": rmse}, fichier, indent=2)

    return rmse


if __name__ == "__main__":
    config = load_config()

    mlflow.set_experiment("recommender-baseline")

    with mlflow.start_run(run_name="baseline-mean"):
        mlflow.log_params({
            "model_type": "movie_mean",
            "test_size": config["data"]["test_size"],
            "seed": config["model"].get(
                "seed", config["data"]["random_seed"]
            )
        })

        rmse = train(config)

        mlflow.log_metric("rmse", rmse)
        mlflow.log_artifact("models/recommender.pkl")
        mlflow.log_artifact("models/metrics.json")

    logger.info("Run MLflow enregistré !")
