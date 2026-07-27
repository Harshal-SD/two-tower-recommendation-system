from fastapi import Request


class Resources:

    def __init__(
        self,
        model,
        user_details,
        movies,
        ratings,
        movie_vec,
    ):
        self.model = model
        self.user_details = user_details
        self.movies = movies
        self.ratings = ratings
        self.movie_vec = movie_vec


def get_resources(request: Request):

    return Resources(
        model=request.app.state.model,
        user_details=request.app.state.user_details,
        movies=request.app.state.movies,
        ratings=request.app.state.ratings,
        movie_vec=request.app.state.movie_vec,
    )