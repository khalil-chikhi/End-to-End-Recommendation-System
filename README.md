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

## Project Structure

*   **`/notebooks`**: Jupyter notebooks for exploration, feature engineering, modeling, and evaluation.  
    *   `eda.ipynb`: Exploratory data analysis.  
    *   `feature_engineering.ipynb`: Feature creation and preprocessing.  
    *   `item_based_cf.ipynb`: Implementation of item-based collaborative filtering.  
    *   `baseline_recommender.ipynb`: Baseline recommendation models.  
    *   `evaluation.ipynb`: Model evaluation and metrics calculation.  
*   **`/src`**: Source code for the recommendation system and API.  
    *   `/recommender`: Recommender system logic.  
        *   `service.py`: Functions and classes for generating recommendations.  
    *   `/api`: API endpoints for serving recommendations.  
        *   `main.py`: FastAPI application entry point.  
*   **`/artifacts`**: Serialized models, encoders, and matrices.  
    *   `user_encoder.joblib`: Saved user encoder.  
    *   `item_encoder.joblib`: Saved item encoder.  
    *   `item_similarity.joblib`: Item similarity matrix.  
    *   `user_item_matrix.joblib`: User–item interaction matrix.  
*   **`Dockerfile`**: Docker configuration for containerizing the application.  
*   **`requirements.txt`**: Python dependencies.  
*   **`README.md`**: Project documentation.  


---

## 📊 Model & Evaluation

- **Model**: Item-Based Collaborative Filtering
- **Similarity**: Cosine similarity on normalized sparse matrices

Evaluation results (capped interactions, per-user split):

| Metric  | @5     | @10    | @20    |
| ------- | ------ | ------ | ------ |
| Recall  | 0.0897 | 0.1306 | 0.1856 |
| HitRate | 0.0670 | 0.0994 | 0.1431 |
| NDCG    | 0.0149 | 0.0120 | 0.0120 |

---

## 🧠 API Endpoints

- `GET /health` — Service health check
- `GET /recommend/{visitorid}?k=10` — Top-K item recommendations
- `GET /metrics` — Model and evaluation metadata

---

## 🐳 Running with Docker

# Build the image:
```bash
bdocker build -t retailrocket-recommender .
```
# Run the container:
```bash
docker run -p 8080:8080 retailrocket-recommender
```

# Access the API:
```bash
http://127.0.0.1:8080/health
```
```bash
http://127.0.0.1:8080/recommend/388556?k=5
```
```bash
http://127.0.0.1:8080/metrics
```
## 🧩 Tech Stack

Python, NumPy, Pandas, SciPy

Scikit-learn

FastAPI

Docker

PostgreSQL

Git

## 📌 Notes

This project is designed to mirror real-world machine learning systems, emphasizing correctness, reproducibility, and deployability rather than model complexity.
