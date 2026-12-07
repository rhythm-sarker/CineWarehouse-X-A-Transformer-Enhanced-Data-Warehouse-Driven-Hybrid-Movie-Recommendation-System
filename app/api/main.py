from fastapi import FastAPI, HTTPException, Query
from sqlalchemy import text
from app.api.schemas import Recommendation, ColdStartRequest
from app.services.engine import get_engine
from app.core.cache import cache_get, cache_set
from app.db.connection import engine

app=FastAPI(
    title="CineWarehouse API",
    version="1.0.0",
    description="Explainable hybrid movie recommendation backend"
)

@app.get("/health")
def health():
    return {"status":"ok"}

@app.get("/recommendations/{user_id}",response_model=list[Recommendation])
def recommendations(user_id:int,top_n:int=Query(10,ge=1,le=50)):
    key=f"rec:{user_id}:{top_n}"
    cached=cache_get(key)
    if cached is not None:return cached
    e=get_engine()
    if user_id not in e.user_movie.index:
        raise HTTPException(404,"User not found. Use cold-start endpoint.")
    result=e.recommend(user_id,top_n)
    cache_set(key,result,600)
    return result

@app.get("/movies/{movie_id}/similar")
def similar(movie_id:int,top_n:int=Query(10,ge=1,le=50)):
    result=get_engine().similar_movies(movie_id,top_n)
    if not result:raise HTTPException(404,"Movie not found.")
    return result

@app.post("/recommendations/cold-start")
def cold_start(payload:ColdStartRequest):
    return get_engine().cold_start(payload.liked_movie_ids)

@app.get("/analytics/top-movies")
def top_movies():
    q=text("""SELECT m.movie_id,m.title,ROUND(AVG(f.rating)::numeric,3) avg_rating,
              COUNT(*) rating_count FROM fact_rating f
              JOIN dim_movie m ON m.movie_key=f.movie_key
              GROUP BY m.movie_id,m.title HAVING COUNT(*)>=10
              ORDER BY avg_rating DESC,rating_count DESC LIMIT 20""")
    import pandas as pd
    return pd.read_sql(q,engine).to_dict("records")

@app.get("/analytics/yearly")
def yearly():
    q=text("""SELECT d.year,ROUND(AVG(f.rating)::numeric,3) avg_rating,
              COUNT(*) rating_count FROM fact_rating f
              JOIN dim_date d ON d.date_key=f.date_key
              GROUP BY d.year ORDER BY d.year""")
    import pandas as pd
    return pd.read_sql(q,engine).to_dict("records")

@app.get("/mining/user-clusters")
def clusters(n_clusters:int=Query(5,ge=2,le=20)):
    return get_engine().user_clusters(n_clusters)

@app.get("/mining/association-rules")
def rules(min_support:float=.02,min_confidence:float=.2):
    return get_engine().rules(min_support,min_confidence)
