# CineWarehouse

**CineWarehouse: An Explainable Data Warehouse-Driven Hybrid Movie Recommendation System Using User Behavior Mining**

This project combines:

- ETL
- PostgreSQL Star Schema
- OLAP analytics
- TF-IDF content recommendation
- Collaborative filtering
- Popularity scoring
- User behavior mining
- Temporal preferences
- K-Means user clustering
- Association-rule mining
- Cold-start recommendation
- Explainability
- FastAPI
- Streamlit
- Redis caching
- Docker
- Offline evaluation and ablation experiments

## Quick start

### Docker

```bash
docker compose up --build
docker compose exec api python scripts/download_movielens.py
docker compose exec api python scripts/run_etl.py
```

Open:

- FastAPI: http://localhost:8000/docs
- Streamlit: http://localhost:8501

### Local

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_movielens.py
python scripts/run_etl.py
uvicorn app.api.main:app --reload
```

In another terminal:

```bash
streamlit run streamlit_app/app.py
```

## Research workflow

1. ETL and data-quality checks.
2. Load the star schema.
3. Run OLAP analytics.
4. Mine user clusters and association rules.
5. Train recommendation components.
6. Evaluate Precision@K, Recall@K and F1@K.
7. Run the ablation experiment.
8. Add richer TMDB metadata for the final publication experiment.
9. Compare baselines against the proposed hybrid model.

**Important:** never copy example metrics into a paper. Report only results generated from your exact dataset, split, preprocessing and random seed.
