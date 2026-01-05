from fastapi import FastAPI, HTTPException, Query
from src.recommender.service import ItemBasedRecommender
from functools import lru_cache
app = FastAPI(title="RetailRocket Recommender API")

recommender = ItemBasedRecommender()


@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/metrics")
def metrics():
    return {
        "model": "item-based collaborative filtering",
        "num_users": recommender.num_users,
        "num_items": recommender.num_items,
        "recall_at_10": 0.1306,
        "hit_rate_at_10": 0.0994,
        "ndcg_at_10": 0.0120
    }


@app.get("/recommend/{visitorid}")
@lru_cache(maxsize=10_000)
def recommend(visitorid: int, k: int = Query(10, ge=1, le=50)):
    """
    Return top-K item recommendations for a visitor
    """
    recommendations = recommender.recommend(visitorid, k)
    if not recommendations:
        raise HTTPException(status_code=404, detail="VisitorID not found")

    return {"visitorid": visitorid, "recommendations": recommendations}
