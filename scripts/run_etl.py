import pandas as pd
from sqlalchemy import text
from app.db.connection import engine
from app.db.schema import Base

def run():
    movies = pd.read_csv("data/raw/movies.csv")
    ratings = pd.read_csv("data/raw/ratings.csv")

    movies["title"] = movies["title"].fillna("Unknown").astype(str).str.strip()
    movies["genres"] = movies["genres"].fillna("").astype(str)
    movies["release_year"] = pd.to_numeric(
        movies["title"].str.extract(r"\((\d{4})\)")[0],
        errors="coerce"
    ).fillna(0).astype(int)

    for c in ["overview","cast","director","keywords","language"]:
        movies[c] = ""
    movies["popularity"] = 0.0

    Base.metadata.create_all(engine)

    with engine.begin() as conn:
        conn.execute(text(
            "TRUNCATE TABLE fact_rating, dim_movie, dim_user, dim_date "
            "RESTART IDENTITY CASCADE"
        ))

    dates = pd.to_datetime(ratings["timestamp"], unit="s").dt.date.drop_duplicates()
    with engine.begin() as conn:
        for d in dates:
            conn.execute(text("""
                INSERT INTO dim_date(date_key,full_date,day,month,quarter,year)
                VALUES(:k,:d,:day,:month,:q,:year)
            """), {
                "k": int(d.strftime("%Y%m%d")), "d": d, "day": d.day,
                "month": d.month, "q": (d.month-1)//3+1, "year": d.year
            })

    users = sorted(ratings.userId.unique())
    with engine.begin() as conn:
        for k, uid in enumerate(users, 1):
            conn.execute(
                text("INSERT INTO dim_user(user_key,user_id) VALUES(:k,:u)"),
                {"k":k,"u":int(uid)}
            )

    with engine.begin() as conn:
        for k, row in enumerate(movies.itertuples(index=False), 1):
            conn.execute(text("""
                INSERT INTO dim_movie
                (movie_key,movie_id,title,genres,overview,cast,director,
                 keywords,language,release_year,popularity)
                VALUES(:k,:mid,:title,:genres,:overview,:cast,:director,
                       :keywords,:language,:year,:pop)
            """), {
                "k":k,"mid":int(row.movieId),"title":row.title,
                "genres":row.genres,"overview":row.overview,"cast":row.cast,
                "director":row.director,"keywords":row.keywords,
                "language":row.language,"year":int(row.release_year),
                "pop":float(row.popularity)
            })

    with engine.begin() as conn:
        for row in ratings.itertuples(index=False):
            d = pd.to_datetime(row.timestamp, unit="s").date()
            conn.execute(text("""
                INSERT INTO fact_rating
                (user_key,movie_key,date_key,user_id,movie_id,rating,timestamp)
                SELECT
                    u.user_key,m.movie_key,:dk,:uid,:mid,:rating,:ts
                FROM dim_user u, dim_movie m
                WHERE u.user_id=:uid AND m.movie_id=:mid
                ON CONFLICT (user_id,movie_id,timestamp) DO NOTHING
            """), {
                "dk":int(d.strftime("%Y%m%d")),
                "uid":int(row.userId),"mid":int(row.movieId),
                "rating":float(row.rating),"ts":int(row.timestamp)
            })

    print("ETL + Star Schema warehouse completed.")

if __name__ == "__main__":
    run()
