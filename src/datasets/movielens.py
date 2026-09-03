import pandas as pd
import torch
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from src.datasets.movielens_dataset import MovieLensDataset
from src.utils.paths import DATA


def load_movies():

    columns = ['movie_id', 'movie_title', 'release_date', 'video_release_date', 'IMDb_URL'] + [f'genre_{i}' for i in range(19)]

    movie_details = pd.read_csv(
        DATA / "u.item",
        sep='|',
        encoding='latin-1',
        names=columns,
        header=None
    )
    movie_df = movie_details.drop(columns='video_release_date')
    movie_df['movie_id'] -= 1

    return movie_df



def load_users():

    user_df = pd.read_csv(
        DATA / "u.user",
        sep='|',
        encoding='latin-1',
        names=['user_id', 'age', 'gender', 'occupation', 'zip code'],
        header=None
    )

    user_df['gender'] = user_df['gender'].map({'M': 0, 'F': 1}).astype(np.int64)

    user_df['user_id'] -= 1

    le = LabelEncoder()
    user_df['occupation'] = le.fit_transform(user_df['occupation'])

    age_mean = user_df['age'].mean()
    age_std = user_df['age'].std()
    user_df['age'] = (user_df['age'] - age_mean) / age_std

    return user_df


def load_ratings():

    ratings_df = pd.read_csv(
        DATA / "u.data",
        sep='\t',
        encoding='latin-1',
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        header=None
    )

    ratings_df = ratings_df.drop('timestamp', axis=1)

    ratings_df['user_id'] -= 1
    ratings_df['movie_id'] -= 1

    return ratings_df


def get_genre_lookup():
    movie_df = load_movies()
    genre_columns = [column for column in movie_df.columns if column.startswith('genre_')]
    return torch.tensor(movie_df[genre_columns].values, dtype=torch.float32)


def prepare_training_data(test_size=0.1, random_state=42, batch_size=128):
    users = load_users()
    movies = load_movies()
    ratings = load_ratings()

    age_lookup = torch.tensor(users['age'].values, dtype=torch.float32)
    gender_lookup = torch.tensor(users['gender'].values, dtype=torch.long)
    occupation_lookup = torch.tensor(users['occupation'].values, dtype=torch.long)
    genre_lookup = get_genre_lookup()

    user_ids = torch.tensor(ratings['user_id'].values, dtype=torch.long)
    movie_ids = torch.tensor(ratings['movie_id'].values, dtype=torch.long)
    rating_values = torch.tensor(ratings['rating'].values, dtype=torch.float32)

    train_user_ids, val_user_ids, train_movie_ids, val_movie_ids, train_ratings, val_ratings = train_test_split(
        user_ids,
        movie_ids,
        rating_values,
        test_size=test_size,
        random_state=random_state,
    )

    train_dataset = MovieLensDataset(
        train_user_ids,
        train_movie_ids,
        train_ratings,
        age_lookup,
        gender_lookup,
        occupation_lookup,
        genre_lookup,
    )
    val_dataset = MovieLensDataset(
        val_user_ids,
        val_movie_ids,
        val_ratings,
        age_lookup,
        gender_lookup,
        occupation_lookup,
        genre_lookup,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'age_lookup': age_lookup,
        'gender_lookup': gender_lookup,
        'occupation_lookup': occupation_lookup,
        'genre_lookup': genre_lookup,
        'users': users,
        'movies': movies,
        'ratings': ratings,
    }
