import os
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.append(".")

from src.db import get_engine


REQUIRED_ARTIFACTS = [
    "artifacts/user_encoder.joblib",
    "artifacts/item_encoder.joblib",
    "artifacts/item_similarity.joblib",
    "artifacts/user_item_matrix.joblib",
]

for path in REQUIRED_ARTIFACTS:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required artifact: {path}")


user_encoder = joblib.load("artifacts/user_encoder.joblib")
item_encoder = joblib.load("artifacts/item_encoder.joblib")
item_similarity = joblib.load("artifacts/item_similarity.joblib")
user_item_matrix = joblib.load("artifacts/user_item_matrix.joblib")


engine = get_engine()

df_eval = pd.read_sql(
    """
    SELECT visitorid, itemid, interaction_strength
    FROM user_item_interactions
    """,
    engine,
)

user_gt = (
    df_eval
    .groupby("visitorid")["itemid"]
    .apply(set)
    .to_dict()
)


all_scores = user_item_matrix @ item_similarity
all_scores = all_scores.toarray()

for u in range(user_item_matrix.shape[0]):
    seen_items = user_item_matrix[u].nonzero()[1]
    all_scores[u, seen_items] = -np.inf


def get_top_k_items(scores, k):
    top_k_idx = np.argpartition(-scores, k, axis=1)[:, :k]
    sorted_idx = np.argsort(
        -scores[np.arange(scores.shape[0])[:, None], top_k_idx],
        axis=1
    )
    return top_k_idx[np.arange(scores.shape[0])[:, None], sorted_idx]


def hitrate_at_k(user_gt, k):
    top_k = get_top_k_items(all_scores, k)
    hits = []

    for user_idx, user_id in enumerate(user_encoder.classes_):
        true_items = user_gt.get(user_id)
        if not true_items:
            continue

        rec_items = set(item_encoder.inverse_transform(top_k[user_idx]))
        hits.append(int(len(rec_items & true_items) > 0))

    return np.mean(hits)


def recall_at_k(user_gt, k):
    top_k = get_top_k_items(all_scores, k)
    recalls = []

    for user_idx, user_id in enumerate(user_encoder.classes_):
        true_items = user_gt.get(user_id)
        if not true_items:
            continue

        rec_items = set(item_encoder.inverse_transform(top_k[user_idx]))
        recalls.append(len(rec_items & true_items) / len(true_items))

    return np.mean(recalls)


def ndcg_at_k(user_gt, k):
    top_k = get_top_k_items(all_scores, k)
    scores = []

    for user_idx, user_id in enumerate(user_encoder.classes_):
        true_items = user_gt.get(user_id)
        if not true_items:
            continue

        rec_items = item_encoder.inverse_transform(top_k[user_idx])

        dcg = 0.0
        for i, item in enumerate(rec_items):
            if item in true_items:
                dcg += 1 / np.log2(i + 2)

        ideal_dcg = sum(1 / np.log2(i + 2) for i in range(min(len(true_items), k)))
        scores.append(dcg / ideal_dcg if ideal_dcg > 0 else 0.0)

    return np.mean(scores)


for k in [5, 10, 20]:
    print(f"HitRate@{k}: {hitrate_at_k(user_gt, k):.4f}")
    print(f"Recall@{k}:  {recall_at_k(user_gt, k):.4f}")
    print(f"NDCG@{k}:    {ndcg_at_k(user_gt, k):.4f}")
    print("-" * 40)
