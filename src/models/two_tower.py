import torch
import torch.nn as nn


class TwoTowerModel(nn.Module):
    def __init__(self, num_user, num_movies, num_embeddings, hidden_dim):
        super().__init__()

        self.user_embeddings = nn.Embedding(
            num_user,
            embedding_dim = num_embeddings
        )

        self.movie_embeddings = nn.Embedding(
            num_movies,
            embedding_dim = num_embeddings
        )

        self.gender_embeddings = nn.Embedding(
            2,
            embedding_dim = 4
        )

        self.occupation_embeddings = nn.Embedding(
            21,
            embedding_dim = 8
        )

        nunits_input_userTower = (
            self.occupation_embeddings.embedding_dim
            + self.gender_embeddings.embedding_dim
            + self.user_embeddings.embedding_dim
            + 1
        )

        self.num_genre = 19
        nunits_input_movieTower = (
            self.num_genre
            + self.movie_embeddings.embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(nunits_input_userTower, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_embeddings)
        )

        self.movie_tower = nn.Sequential(
            nn.Linear(nunits_input_movieTower, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_embeddings)
        )

    # User Tower
    def encode_user(self, user_id, age, gender, occupation):
        user_vec = self.user_embeddings(user_id)
        age_vec = age.unsqueeze(1)
        gender_vec = self.gender_embeddings(gender)
        occupation_vec = self.occupation_embeddings(occupation)
        user_features = torch.cat(
            [
                user_vec,
                gender_vec,
                occupation_vec,
                age_vec
            ],
            dim = 1
        )

        user_vec = self.user_tower(user_features)

        return user_vec


    # Movie Tower
    def encode_movie(self, movie_id, genre):

        movie_vec = self.movie_embeddings(movie_id)
        movie_features = torch.cat(
            [
                movie_vec,
                genre
            ],
            dim = 1
        )
        movie_vec = self.movie_tower(movie_features)

        return movie_vec

    def forward(self,user_id,age,gender,occupation,movie_id,genres):

        user_vec = self.encode_user(
            user_id,
            age,
            gender,
            occupation
        )

        movie_vec = self.encode_movie(
            movie_id,
            genres
        )

        prediction = (user_vec * movie_vec).sum(dim = 1)

        return prediction

            