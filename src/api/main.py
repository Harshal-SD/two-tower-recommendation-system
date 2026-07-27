from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.inference.loader import (
    load_model,
    load_movie_vectors,
)

from src.datasets.movielens import (
    load_movies,
    load_users,
    load_ratings,
)

from src.api.routes.recommendation import router as recommendation_router


@asynccontextmanager
async def lifespan(app: FastAPI):

    model = load_model()
    users = load_users().set_index("user_id")
    movies = load_movies()
    ratings = load_ratings()
    movie_vec = load_movie_vectors()

    app.state.model = model
    app.state.user_details = users
    app.state.movies = movies
    app.state.ratings = ratings
    app.state.movie_vec = movie_vec

    print("Resources loaded successfully!")

    yield

    print("Shutting down...")


app = FastAPI(
    title="Movie Recommendation API",
    description="Two-Tower recommendation system built with PyTorch and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)
    
app.include_router(recommendation_router)


@app.get("/")
def home():
    return {"message": "Recommendation API is running!"}