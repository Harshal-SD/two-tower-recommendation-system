import torch

from src.inference.retriever import retrieve_topk


def recommend(
    resources,
    user_id: int,
    top_k: int = 10,
):

    user_details = resources.user_details
    ratings = resources.ratings
    movies = resources.movies
    movie_vec = resources.movie_vec
    model = resources.model

    if user_id not in user_details.index:
        raise ValueError(f"Unknown user_id: {user_id}")

    user = user_details.loc[user_id]

    device = next(model.parameters()).device

    age = torch.tensor([user["age"]], dtype=torch.float32).to(device)

    gender = torch.tensor([user["gender"]], dtype=torch.long).to(device)

    occupation = torch.tensor(
        [user["occupation"]],
        dtype=torch.long,
    ).to(device)

    user_tensor = torch.tensor(
        [user_id],
        dtype=torch.long,
    ).to(device)

    with torch.no_grad():
        user_vec = model.encode_user(
            user_tensor,
            age,
            gender,
            occupation,
        )

    watched_movies = ratings.loc[
        ratings["user_id"] == user_id,
        "movie_id",
    ].tolist()

    movie_ids, scores = retrieve_topk(
        user_vec,
        movie_vec,
        watched_movies,
        top_k=top_k,
    )

    movie_ids = movie_ids.cpu().numpy()

    recommended_movies = (
        movies.set_index("movie_id")
        .loc[movie_ids]
        .reset_index()
    )

    recommended_movies["score"] = scores.cpu().numpy()

    return recommended_movies[
        ["movie_id", "movie_title", "score"]
    ].to_dict(orient="records")