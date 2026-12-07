from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def kmeans(features,n_clusters=5):
    scaler=StandardScaler()
    X=scaler.fit_transform(features)
    model=KMeans(n_clusters=n_clusters,n_init=10,random_state=42)
    return model.fit_predict(X),model,scaler
