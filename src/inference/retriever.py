import torch

def retrieve_topk(user_vec, movie_vec, watched_movies=None, top_k=10):

    """
    Retrieve the top-k highest scoring movies for a user embedding.
    """
    
    scores = movie_vec @ user_vec.T

    # print(scores.shape)
    # print(scores.min(), '\n', scores.max(), '\n', scores.mean())

    scores.squeeze_()

    if watched_movies is not None:
        scores[watched_movies] = -float("inf")
    # print(len(watched_movies))

    # print(scores[watched_movies])

    values, idx = torch.topk(scores, k = top_k)

    return idx, values