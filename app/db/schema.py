from sqlalchemy import Column, Integer, BigInteger, Float, String, Date, ForeignKey, UniqueConstraint
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class DimDate(Base):
    __tablename__ = "dim_date"
    date_key = Column(Integer, primary_key=True)
    full_date = Column(Date, unique=True, nullable=False)
    day = Column(Integer, nullable=False)
    month = Column(Integer, nullable=False)
    quarter = Column(Integer, nullable=False)
    year = Column(Integer, nullable=False)

class DimUser(Base):
    __tablename__ = "dim_user"
    user_key = Column(Integer, primary_key=True)
    user_id = Column(Integer, unique=True, nullable=False)

class DimMovie(Base):
    __tablename__ = "dim_movie"
    movie_key = Column(Integer, primary_key=True)
    movie_id = Column(Integer, unique=True, nullable=False)
    title = Column(String, nullable=False)
    genres = Column(String)
    overview = Column(String)
    cast = Column(String)
    director = Column(String)
    keywords = Column(String)
    language = Column(String)
    release_year = Column(Integer)
    popularity = Column(Float)

class FactRating(Base):
    __tablename__ = "fact_rating"
    rating_key = Column(BigInteger, primary_key=True, autoincrement=True)
    user_key = Column(Integer, ForeignKey("dim_user.user_key"), nullable=False)
    movie_key = Column(Integer, ForeignKey("dim_movie.movie_key"), nullable=False)
    date_key = Column(Integer, ForeignKey("dim_date.date_key"))
    user_id = Column(Integer, nullable=False)
    movie_id = Column(Integer, nullable=False)
    rating = Column(Float, nullable=False)
    timestamp = Column(BigInteger)
    __table_args__ = (
        UniqueConstraint("user_id","movie_id","timestamp",name="uq_rating_event"),
    )
