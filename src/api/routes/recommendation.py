from fastapi import APIRouter, Depends

from src.api.dependencies import (
    Resources,
    get_resources,
)

from src.inference.recommender import recommend

router = APIRouter()


@router.get("/recommend/{user_id}")
def get_recommendations(
    user_id: int,
    resources: Resources = Depends(get_resources),
):

    return recommend(
        resources=resources,
        user_id=user_id,
    )