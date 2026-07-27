import torch
from sklearn.model_selection import train_test_split

from src.datasets.movielens import (
    load_movies,
    load_users,
    load_ratings,
)


def preprocess_data(test_size=0.2, random_state=42):

    # -------------------------
    # Load data
    # -------------------------

    movie_df = load_movies()
    user_df = load_users()
    ratings_df = load_ratings()

    # -------------------------
    # Genre lookup
    # -------------------------

    genre_columns = [f"genre_{i}" for i in range(19)]

    genre_lookup = torch.tensor(
        movie_df[genre_columns].values,
        dtype=torch.float32,
    )

    # -------------------------
    # User lookup tensors
    # -------------------------

    age_lookup = torch.tensor(
        user_df["age"].values,
        dtype=torch.float32,
    )

    gender_lookup = torch.tensor(
        user_df["gender"].values,
        dtype=torch.long,
    )

    occupation_lookup = torch.tensor(
        user_df["occupation"].values,
        dtype=torch.long,
    )

    # -------------------------
    # Train/Test split
    # -------------------------

    train_df, test_df = train_test_split(
        ratings_df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    # -------------------------
    # Train tensors
    # -------------------------

    train = {
        "user_id": torch.tensor(
            train_df["user_id"].values,
            dtype=torch.long,
        ),
        "movie_id": torch.tensor(
            train_df["movie_id"].values,
            dtype=torch.long,
        ),
        "ratings": torch.tensor(
            train_df["rating"].values,
            dtype=torch.float32,
        ),
    }

    # -------------------------
    # Test tensors
    # -------------------------

    test = {
        "user_id": torch.tensor(
            test_df["user_id"].values,
            dtype=torch.long,
        ),
        "movie_id": torch.tensor(
            test_df["movie_id"].values,
            dtype=torch.long,
        ),
        "ratings": torch.tensor(
            test_df["rating"].values,
            dtype=torch.float32,
        ),
    }

    lookup = {
        "age": age_lookup,
        "gender": gender_lookup,
        "occupation": occupation_lookup,
        "genre": genre_lookup,
    }

    metadata = {
        "users": user_df,
        "movies": movie_df,
    }

    return {
        "train": train,
        "test": test,
        "lookup": lookup,
        "metadata": metadata,
    }