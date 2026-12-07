import numpy as np
from app.services.engine import get_engine

def precision_recall_at_k(recommended,relevant,k=10):
    rec=list(recommended)[:k]
    rel=set(relevant)
    if not rec:return 0,0
    hits=len(set(rec)&rel)
    return hits/len(rec), hits/len(rel) if rel else 0

def evaluate(k=10,threshold=4.0):
    e=get_engine()
    r=e.ratings.sort_values(["user_id","timestamp"])
    test=r.groupby("user_id").tail(1)
    train=r.drop(test.index)

    old=e.ratings
    e.ratings=train
    e.user_movie=train.pivot_table(
        index="user_id",columns="movie_id",values="rating",
        aggfunc="mean"
    ).fillna(0)
    from sklearn.metrics.pairwise import cosine_similarity
    e.user_ids=list(e.user_movie.index)
    e.user_similarity=cosine_similarity(e.user_movie)

    ps,rs=[],[]
    for uid,g in test.groupby("user_id"):
        if uid not in e.user_movie.index:continue
        relevant=g.loc[g.rating>=threshold,"movie_id"].tolist()
        if not relevant:continue
        rec=[x["movie_id"] for x in e.recommend(uid,k)]
        p,rcl=precision_recall_at_k(rec,relevant,k)
        ps.append(p);rs.append(rcl)

    e.ratings=old
    p=float(np.mean(ps)) if ps else 0
    r=float(np.mean(rs)) if rs else 0
    f=2*p*r/(p+r) if p+r else 0
    return {"Precision@K":p,"Recall@K":r,"F1@K":f,"K":k}

if __name__=="__main__":
    print(evaluate())
