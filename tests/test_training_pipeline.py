import torch

from src.datasets.movielens import prepare_training_data


def test_prepare_training_data_creates_train_and_validation_loaders():
    prepared = prepare_training_data(test_size=0.1, random_state=42, batch_size=32)

    assert prepared["train_loader"] is not None
    assert prepared["val_loader"] is not None
    assert len(prepared["train_loader"].dataset) > 0
    assert len(prepared["val_loader"].dataset) > 0

    sample = next(iter(prepared["train_loader"]))
    assert len(sample) == 7

    user_id, age, gender, occupation, movie_id, genre, rating = sample
    assert user_id.dtype == torch.long
    assert age.dtype == torch.float32
    assert gender.dtype == torch.long
    assert occupation.dtype == torch.long
    assert movie_id.dtype == torch.long
    assert genre.dtype == torch.float32
    assert rating.dtype == torch.float32
