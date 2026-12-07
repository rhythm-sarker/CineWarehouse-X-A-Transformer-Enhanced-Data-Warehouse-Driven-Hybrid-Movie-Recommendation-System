from pydantic import BaseModel, Field

class Recommendation(BaseModel):
    movie_id:int
    title:str
    genres:str=""
    score:float
    reasons:list[str]=[]

class ColdStartRequest(BaseModel):
    liked_movie_ids:list[int]=Field(min_length=1,max_length=20)
