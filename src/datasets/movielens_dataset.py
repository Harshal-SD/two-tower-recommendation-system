import torch
from torch.utils.data import Dataset


class MovieLensDataset(Dataset):

    def __init__(
        self,
        user_id,
        movie_id,
        ratings,
        age_lookup,
        gender_lookup,
        occupation_lookup,
        genre_lookup,
    ):

        self.user_id = user_id
        self.movie_id = movie_id
        self.ratings = ratings

        self.age_lookup = age_lookup
        self.gender_lookup = gender_lookup
        self.occupation_lookup = occupation_lookup
        self.genre_lookup = genre_lookup

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):

        user_id = self.user_id[idx]
        movie_id = self.movie_id[idx]

        age = self.age_lookup[user_id]
        gender = self.gender_lookup[user_id]
        occupation = self.occupation_lookup[user_id]
        genre = self.genre_lookup[movie_id]
        rating = self.ratings[idx]

        return (
            user_id,
            age,
            gender,
            occupation,
            movie_id,
            genre,
            rating,
        )