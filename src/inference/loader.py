import json

import torch

from src.models.two_tower import TwoTowerModel
from src.utils.paths import ARTIFACTS


def load_model():
    """Load the trained Two-Tower model from disk."""

    with open(ARTIFACTS / "config.json", "r") as f:
        config = json.load(f)

    model = TwoTowerModel(**config)

    model.load_state_dict(
        torch.load(ARTIFACTS / "two_tower_model.pth", map_location=torch.device("cpu"))
    )

    model.eval()

    return model


def load_movie_vectors():
    """Load the precomputed movie vectors from disk."""

    movie_vectors_path = ARTIFACTS / "movie_vectors.pt"
    if not movie_vectors_path.exists():
        raise FileNotFoundError(f"Missing movie vector artifact: {movie_vectors_path}")

    movie_vectors = torch.load(movie_vectors_path, map_location="cpu")

    return movie_vectors


try:
    movie_vectors = load_movie_vectors()
except FileNotFoundError:
    movie_vectors = None
