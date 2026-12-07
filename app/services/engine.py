from functools import lru_cache
import numpy as np
import pandas as pd
from sqlalchemy import text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules

from app.db.connection import engine
from app.core.config import settings

def load_movies():
    q = text("""SELECT movie_id,title,genres,overview,cast,director,keywords,
                       language,release_year,popularity FROM dim_movie""")
    df = pd.read_sql(q, engine)
    for c in ["genres","overview","cast","director","keywords","language"]:
        df[c] = df[c].fillna("")
    return df

def load_ratings():
    return pd.read_sql(
        text("SELECT user_id,movie_id,rating,timestamp FROM fact_rating"),
        engine
    )

class RecommendationEngine:
    def __init__(self):
        self.movies = load_movies()
        self.ratings = load_ratings()
        self.movie_index = {int(x): i for i,x in enumerate(self.movies.movie_id)}

        self.movies["text"] = (
            self.movies.title + " " + self.movies.genres + " " +
            self.movies.overview + " " + self.movies.cast + " " +
            self.movies.director + " " + self.movies.keywords + " " +
            self.movies.language
        )

        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1,2),
            min_df=1, max_features=50000
        )
        self.tfidf = self.vectorizer.fit_transform(self.movies.text)
        self.content_similarity = cosine_similarity(self.tfidf)

        self.user_movie = self.ratings.pivot_table(
            index="user_id", columns="movie_id",
            values="rating", aggfunc="mean"
        ).fillna(0)

        self.user_ids = list(self.user_movie.index)
        self.user_similarity = cosine_similarity(self.user_movie)

        self.movie_stats = self.ratings.groupby("movie_id").agg(
            avg_rating=("rating","mean"),
            rating_count=("rating","count")
        ).reset_index()

        self.movie_stats["count_log"] = np.log1p(self.movie_stats.rating_count)
        mx = max(self.movie_stats.count_log.max(), 1)
        self.movie_stats["pop_score"] = (
            0.7*(self.movie_stats.avg_rating/5) +
            0.3*(self.movie_stats.count_log/mx)
        )

    def _norm(self, d):
        if not d: return {}
        a = np.array(list(d.values()), dtype=float)
        lo, hi = a.min(), a.max()
        if hi-lo < 1e-12: return {k:0.0 for k in d}
        return {k:float((v-lo)/(hi-lo)) for k,v in d.items()}

    def similar_movies(self, movie_id, top_n=10):
        if movie_id not in self.movie_index: return []
        i = self.movie_index[movie_id]
        scores = self.content_similarity[i]
        order = np.argsort(scores)[::-1]
        out=[]
        for j in order:
            mid=int(self.movies.iloc[j].movie_id)
            if mid==movie_id: continue
            out.append({
                "movie_id":mid,
                "title":self.movies.iloc[j].title,
                "genres":self.movies.iloc[j].genres,
                "score":float(scores[j])
            })
            if len(out)==top_n: break
        return out

    def collaborative(self, user_id):
        if user_id not in self.user_movie.index: return {}
        u=self.user_ids.index(user_id)
        sims=self.user_similarity[u].copy()
        sims[u]=0
        scores=np.dot(sims,self.user_movie.values)/(np.sum(abs(sims))+1e-9)
        rated=set(self.ratings[self.ratings.user_id==user_id].movie_id)
        return {int(m):float(s) for m,s in zip(self.user_movie.columns,scores)
                if int(m) not in rated}

    def behavioral(self, user_id):
        r=self.ratings[self.ratings.user_id==user_id]
        if r.empty: return {}
        x=r.merge(self.movies[["movie_id","genres"]],on="movie_id")
        gs={}
        for row in x.itertuples():
            w=max(float(row.rating)-2.5,0)+0.1
            for g in str(row.genres).split("|"):
                if g and g!="(no genres listed)": gs[g]=gs.get(g,0)+w
        total=sum(gs.values()) or 1
        gs={g:v/total for g,v in gs.items()}
        return {
            int(row.movie_id):sum(gs.get(g,0) for g in str(row.genres).split("|"))
            for row in self.movies.itertuples()
        }

    def temporal(self, user_id):
        r=self.ratings[self.ratings.user_id==user_id].copy()
        if r.empty: return {}
        r["date"]=pd.to_datetime(r.timestamp,unit="s",errors="coerce")
        last=r.date.max()
        r["age"]=(last-r.date).dt.total_seconds()/86400
        r["weight"]=np.exp(-r.age/180)
        s=(r.rating*r.weight).groupby(r.movie_id).sum()
        mx=s.max() or 1
        return {int(k):float(v/mx) for k,v in s.items()}

    def popularity(self):
        return dict(zip(self.movie_stats.movie_id.astype(int),
                         self.movie_stats.pop_score.astype(float)))

    def recommend(self,user_id,top_n=10):
        cf=self._norm(self.collaborative(user_id))
        beh=self._norm(self.behavioral(user_id))
        tmp=self._norm(self.temporal(user_id))
        pop=self._norm(self.popularity())
        rated=set(self.ratings[self.ratings.user_id==user_id].movie_id)
        candidates=(set(cf)|set(beh)|set(tmp)|set(pop))-rated

        result=[]
        for mid in candidates:
            score=(
                settings.collab_weight*cf.get(mid,0)+
                settings.popularity_weight*pop.get(mid,0)+
                settings.behavior_weight*beh.get(mid,0)+
                settings.temporal_weight*tmp.get(mid,0)
            )
            movie=self.movies[self.movies.movie_id==mid].iloc[0]
            reasons=[]
            if cf.get(mid,0)>.5: reasons.append("similar users liked this")
            if beh.get(mid,0)>.5: reasons.append("matches your preferred genres")
            if tmp.get(mid,0)>.5: reasons.append("matches recent preferences")
            if pop.get(mid,0)>.7: reasons.append("strong overall popularity")
            result.append({
                "movie_id":int(mid),"title":movie.title,
                "genres":movie.genres,"score":float(score),
                "reasons":reasons or ["combined hybrid score"]
            })
        return sorted(result,key=lambda x:x["score"],reverse=True)[:top_n]

    def cold_start(self,liked_ids,top_n=10):
        valid=[m for m in liked_ids if m in self.movie_index]
        if not valid:return []
        profile=sum(self.tfidf[self.movie_index[m]] for m in valid)/len(valid)
        scores=cosine_similarity(profile,self.tfidf).ravel()
        order=np.argsort(scores)[::-1]
        out=[]
        for i in order:
            mid=int(self.movies.iloc[i].movie_id)
            if mid in valid:continue
            out.append({
                "movie_id":mid,"title":self.movies.iloc[i].title,
                "genres":self.movies.iloc[i].genres,"score":float(scores[i]),
                "reasons":["content profile from selected favorite movies"]
            })
            if len(out)==top_n:break
        return out

    def user_clusters(self,n_clusters=5):
        if self.user_movie.empty:return []
        f=pd.DataFrame({
            "user_id":self.user_movie.index,
            "avg_rating":self.user_movie.replace(0,np.nan).mean(axis=1).fillna(0),
            "rated_count":(self.user_movie>0).sum(axis=1)
        })
        X=StandardScaler().fit_transform(f[["avg_rating","rated_count"]])
        k=min(n_clusters,max(1,len(f)))
        f["cluster"]=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(X)
        return f.to_dict(orient="records")

    def rules(self,min_support=.02,min_confidence=.2):
        high=self.ratings[self.ratings.rating>=4]
        basket=high.assign(v=1).pivot_table(
            index="user_id",columns="movie_id",values="v",
            fill_value=0,aggfunc="max"
        ).astype(bool)
        if basket.empty:return []
        freq=apriori(basket,min_support=min_support,use_colnames=True)
        if freq.empty:return []
        rules=association_rules(
            freq,metric="confidence",min_threshold=min_confidence
        ).sort_values("lift",ascending=False).head(50)
        names=dict(zip(self.movies.movie_id,self.movies.title))
        return [{
            "antecedents":[names.get(int(x),str(x)) for x in r.antecedents],
            "consequents":[names.get(int(x),str(x)) for x in r.consequents],
            "support":float(r.support),
            "confidence":float(r.confidence),
            "lift":float(r.lift)
        } for _,r in rules.iterrows()]

@lru_cache(maxsize=1)
def get_engine():
    return RecommendationEngine()
