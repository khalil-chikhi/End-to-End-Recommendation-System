# Production-Ready Item-Based Recommendation System

This project implements an end-to-end, production-style recommendation system using the RetailRocket e-commerce dataset.  
It covers the full lifecycle from data processing and offline evaluation to API-based inference and containerized deployment.

---

## 🚀 Features

- Item-based collaborative filtering using cosine similarity on sparse user–item interactions
- Robust offline evaluation with Recall@K, HitRate@K, and NDCG@K
- FastAPI service for real-time recommendations
- Dockerized deployment for reproducibility
- Caching for low-latency repeated inference
- Monitoring-style `/metrics` endpoint

---

## 🗂 Project Structure

.
├── notebooks/
│ ├── eda.ipynb
│ ├── feature_engineering.ipynb
│ ├── item_based_cf.ipynb
│ ├── baseline_recommender.ipynb
│ └── evaluation.ipynb
│
├── src/
│ ├── recommender/
│ │ └── service.py
│ └── api/
│ └── main.py
│
├── artifacts/
│ ├── user_encoder.joblib
│ ├── item_encoder.joblib
│ ├── item_similarity.joblib
│ └── user_item_matrix.joblib
│
├── Dockerfile
├── requirements.txt
└── README.md

---

## 📊 Model & Evaluation

- **Model**: Item-Based Collaborative Filtering
- **Similarity**: Cosine similarity on normalized sparse matrices

Evaluation results (capped interactions, per-user split):

| Metric  | @5     | @10    | @20    |
| ------- | ------ | ------ | ------ |
| Recall  | —      | 0.1306 | 0.1856 |
| HitRate | 0.0670 | 0.0994 | 0.1431 |
| NDCG    | 0.0149 | 0.0120 | 0.0120 |

---

## 🧠 API Endpoints

- `GET /health` — Service health check
- `GET /recommend/{visitorid}?k=10` — Top-K item recommendations
- `GET /metrics` — Model and evaluation metadata

---

## 🐳 Running with Docker

Build the image:

````bash
docker build -t retailrocket-recommender .

Run the container:

```bash
docker run -p 8080:8080 retailrocket-recommender

Access the API:

```bash
http://127.0.0.1:8080/health
http://127.0.0.1:8080/recommend/388556?k=5
http://127.0.0.1:8080/metrics

🧩 Tech Stack

Python, NumPy, Pandas, SciPy

Scikit-learn

FastAPI

Docker

PostgreSQL

Git

📌 Notes

This project is designed to mirror real-world machine learning systems, emphasizing correctness, reproducibility, and deployability rather than model complexity.
````
