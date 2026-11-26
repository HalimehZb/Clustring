import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
data=pd.read_csv("data.csv")

x=data.iloc[:,1:]

normal=StandardScaler()
x_new=normal.fit_transform(x)

Kmean=KMeans(n_clusters=3,n_init=10,random_state=42)
label_KMean=Kmean.fit_predict(x_new)

hcal=AgglomerativeClustering(n_clusters=3)
label_hcal=hcal.fit_predict(x_new)

db=DBSCAN(eps=0.5,min_samples=5,metric='euclidean')
label_DBSCAN=db.fit_predict(x_new)
plt.scatter(x_new[:,0], x_new[:,1], c=label_KMean)
plt.show()
plt.scatter(x_new[: ,0],x_new[:,1],c=label_hcal)
plt.show()
plt.scatter(x_new[:,0],x_new[:,1],c=label_DBSCAN)
plt.show()
