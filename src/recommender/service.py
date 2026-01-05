import joblib
import numpy as np
from pathlib import Path

ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "notebooks/artifacts"


class ItemBasedRecommender:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.user_encoder = joblib.load(artifacts_dir / "user_encoder.joblib")
        self.item_encoder = joblib.load(artifacts_dir / "item_encoder.joblib")
        self.item_similarity = joblib.load(artifacts_dir / "item_similarity.joblib")
        self.user_item_matrix = joblib.load(artifacts_dir / "user_item_matrix.joblib")

        self.num_items = self.item_similarity.shape[0]
        self.num_users = self.user_item_matrix.shape[0]
        self.num_items = self.user_item_matrix.shape[1]
    def recommend(self, visitorid: int, k: int = 10):
        if visitorid not in self.user_encoder.classes_:
            return []

        user_idx = self.user_encoder.transform([visitorid])[0]

        scores = self.user_item_matrix[user_idx] @ self.item_similarity
        scores = scores.toarray().ravel()

        seen_items = self.user_item_matrix[user_idx].nonzero()[1]
        scores[seen_items] = -np.inf

        top_idx = np.argpartition(-scores, k)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        item_ids = self.item_encoder.inverse_transform(top_idx)

        return [
            {"itemid": int(item_id), "score": float(scores[idx])}
            for item_id, idx in zip(item_ids, top_idx)
        ]
