import os
import requests
import pandas as pd
import streamlit as st

API=os.getenv("API_URL","http://localhost:8000")

st.set_page_config(page_title="CineWarehouse",page_icon="🎬",layout="wide")
st.title("🎬 CineWarehouse")
st.caption("Explainable Data Warehouse-Driven Hybrid Movie Recommendation System")

page=st.sidebar.radio("Module",[
    "Recommendations","Similar Movies","Cold Start",
    "OLAP Analytics","Data Mining"
])

def get(path,params=None):
    r=requests.get(API+path,params=params,timeout=120)
    r.raise_for_status()
    return r.json()

if page=="Recommendations":
    uid=st.number_input("User ID",1,100000,1)
    k=st.slider("Top-N",5,30,10)
    if st.button("Recommend"):
        try:
            data=get(f"/recommendations/{uid}",{"top_n":k})
            for x in data:
                st.subheader(x["title"])
                st.write(x["genres"])
                st.metric("Hybrid score",f'{x["score"]:.3f}')
                st.write("Why:",", ".join(x["reasons"]))
        except Exception as e:st.error(str(e))

elif page=="Similar Movies":
    mid=st.number_input("Movie ID",1,100000,1)
    if st.button("Find Similar"):
        try:st.dataframe(pd.DataFrame(get(f"/movies/{mid}/similar")))
        except Exception as e:st.error(str(e))

elif page=="Cold Start":
    raw=st.text_input("Favorite Movie IDs","1,2,3")
    if st.button("Recommend"):
        ids=[int(x.strip()) for x in raw.split(",") if x.strip()]
        r=requests.post(API+"/recommendations/cold-start",
                         json={"liked_movie_ids":ids},timeout=120)
        r.raise_for_status()
        st.dataframe(pd.DataFrame(r.json()))

elif page=="OLAP Analytics":
    st.subheader("Top Movies")
    st.dataframe(pd.DataFrame(get("/analytics/top-movies")))
    st.subheader("Yearly Ratings")
    y=pd.DataFrame(get("/analytics/yearly"))
    st.dataframe(y)
    if not y.empty:st.line_chart(y.set_index("year")["rating_count"])

else:
    st.subheader("User Clustering")
    k=st.slider("Clusters",2,10,5)
    if st.button("Cluster Users"):
        st.dataframe(pd.DataFrame(get("/mining/user-clusters",{"n_clusters":k})))
    st.subheader("Association Rules")
    if st.button("Mine Rules"):
        st.dataframe(pd.DataFrame(get("/mining/association-rules")))
