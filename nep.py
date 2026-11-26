import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering


data=pd.read_csv("data.csv")

x=pd.iloc[:,1:]

normal=StandardScaler()
x_new=normal.fit_transform(x)

Kmean=KMeans(n_clusters=3,n_init=10,random_state=42)
label_KMean=Kmean.fit_predict(x_new)

hcal=AgglomerativeClustering(n_clusters=3)
label_hcal=hcal.fit_predict(x_new)