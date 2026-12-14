import logging

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path="configs/config.yaml"):
    """Lire les paramètres du projet."""
    with open(config_path, encoding="utf-8") as fichier:
        return yaml.safe_load(fichier)


def load_ratings(config):
    """Charger les notes MovieLens dans un tableau."""
    df = pd.read_csv(
        config["data"]["raw_path"],
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python"
    )

    logger.info(f"Dataset chargé : {len(df)} notes")
    logger.info(f"Utilisateurs : {df['user_id'].nunique()}")
    logger.info(f"Films notés : {df['movie_id'].nunique()}")

    return df


def preprocess(df, config):
    """Nettoyer les données et sauvegarder le résultat."""
    df = df.dropna(subset=["user_id", "movie_id", "rating"])

    df = df.drop_duplicates(
        subset=["user_id", "movie_id"]
    ).copy()

    df["rating_normalized"] = df["rating"] / 5.0

    output_path = config["data"]["processed_path"]
    df.to_csv(output_path, index=False)

    logger.info(f"Données nettoyées : {len(df)} notes")
    logger.info(f"Fichier créé : {output_path}")

    return df


if __name__ == "__main__":
    config = load_config()
    df = load_ratings(config)
    df = preprocess(df, config)
