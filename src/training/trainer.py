import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.datasets.movielens import prepare_training_data
from src.inference.build_movie_vector import build_movie_vectors
from src.models.two_tower import TwoTowerModel
from src.utils.paths import ARTIFACTS


class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        criterion,
        device,
    ):

        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def _move_batch_to_device(self, batch):
        user_id, age, gender, occupation, movie_id, genre, ratings = batch
        return (
            user_id.to(self.device),
            age.to(self.device),
            gender.to(self.device),
            occupation.to(self.device),
            movie_id.to(self.device),
            genre.to(self.device),
            ratings.to(self.device),
        )

    def train_one_epoch(self, dataloader):

        self.model.train()

        running_loss = 0.0

        for batch in tqdm(dataloader, leave=False):
            user_id, age, gender, occupation, movie_id, genre, ratings = self._move_batch_to_device(batch)

            self.optimizer.zero_grad()

            predictions = self.model(
                user_id,
                age,
                gender,
                occupation,
                movie_id,
                genre,
            )

            loss = self.criterion(predictions, ratings)

            loss.backward()

            self.optimizer.step()

            running_loss += loss.item() * ratings.size(0)

        epoch_loss = running_loss / len(dataloader.dataset)

        epoch_rmse = torch.sqrt(torch.tensor(epoch_loss)).item()

        return epoch_loss, epoch_rmse

    def evaluate(self, dataloader):
        self.model.eval()

        running_loss = 0.0

        with torch.no_grad():
            for batch in dataloader:
                user_id, age, gender, occupation, movie_id, genre, ratings = self._move_batch_to_device(batch)

                predictions = self.model(
                    user_id,
                    age,
                    gender,
                    occupation,
                    movie_id,
                    genre,
                )
                loss = self.criterion(predictions, ratings)
                running_loss += loss.item() * ratings.size(0)

        epoch_loss = running_loss / len(dataloader.dataset)
        epoch_rmse = torch.sqrt(torch.tensor(epoch_loss)).item()

        return epoch_loss, epoch_rmse


def train_and_save_artifacts(
    epochs=30,
    learning_rate=1e-4,
    batch_size=256,
    hidden_dim=64,
    num_embeddings=32,
    device=None,
):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    prepared = prepare_training_data(batch_size=batch_size)
    train_loader = prepared['train_loader']
    val_loader = prepared['val_loader']

    config = {
        'num_user': int(prepared['users'].shape[0]),
        'num_movies': int(prepared['movies'].shape[0]),
        'num_embeddings': num_embeddings,
        'hidden_dim': hidden_dim,
    }

    model = TwoTowerModel(**config)
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.MSELoss()
    trainer = Trainer(model, optimizer, criterion, device)

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        train_loss, train_rmse = trainer.train_one_epoch(train_loader)
        val_loss, val_rmse = trainer.evaluate(val_loader)
        print(f"Epoch {epoch + 1}/{epochs} | train_loss={train_loss:.4f} | train_rmse={train_rmse:.4f} | val_loss={val_loss:.4f} | val_rmse={val_rmse:.4f}")

    torch.save(model.state_dict(), ARTIFACTS / 'two_tower_model.pth')

    with open(ARTIFACTS / 'config.json', 'w') as handle:
        json.dump(config, handle, indent=2)

    torch.save(prepared['genre_lookup'], ARTIFACTS / 'genre_lookup.pt')
    torch.save(prepared['gender_lookup'], ARTIFACTS / 'gender_lookup.pt')
    torch.save(prepared['age_lookup'], ARTIFACTS / 'age_lookup.pt')
    torch.save(prepared['occupation_lookup'], ARTIFACTS / 'occupation_lookup.pt')

    prepared['movies'].to_csv(ARTIFACTS / 'movie_details.csv', index=False)

    build_movie_vectors()

    return model, config


if __name__ == '__main__':
    train_and_save_artifacts()