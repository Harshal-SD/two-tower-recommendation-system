import torch

from src.datasets.movielens import get_genre_lookup
from src.inference.loader import load_model
from src.utils.paths import ARTIFACTS


def build_movie_vectors():
    model = load_model()
    model.eval()

    genre_lookup = get_genre_lookup()

    device = next(model.parameters()).device

    movie_ids = torch.arange(
        genre_lookup.shape[0],
        device=device
    )

    genre_lookup = genre_lookup.to(device)

    with torch.no_grad():
        movie_vectors = model.encode_movie(
            movie_ids,
            genre_lookup
        )

    torch.save(
        movie_vectors.cpu(),
        ARTIFACTS / "movie_vectors.pt"
    )


if __name__ == "__main__":
    build_movie_vectors()