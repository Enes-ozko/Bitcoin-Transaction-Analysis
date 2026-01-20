import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("1-Préparation et Normalisation des Données ")

df = pd.read_csv('btc_1_an.csv')

# Conversion/Nettoyage 
df['Date'] = pd.to_datetime(df['Timestamp'], unit='s')
df.set_index('Date', inplace=True)
df.drop('Timestamp', axis=1, inplace=True)

# Features utilisées (variables)
features = ['Open', 'High', 'Low', 'Close', 'Volume']
X = df[features]

# Normalisation 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


print("2-Méthode du Coude : Recherche du K optimal")
# Calcul de l'inertie pour différentes valeurs de K
inertia = []
K_range = range(1, 11)
for k_val in K_range:
    kmeans_elbow = KMeans(n_clusters=k_val, random_state=42, n_init='auto') 
    kmeans_elbow.fit(X_scaled)
    inertia.append(kmeans_elbow.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(K_range, inertia, marker='o', linestyle='--', color='b')
plt.title('Méthode du Coude')
plt.xlabel('Nombre de clusters (k)')
plt.ylabel('Inertie')
plt.grid(True)
plt.xticks(K_range)
plt.show() 


k = 4 
print(f"3-Application K-MEANS avec k={k} ")

kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')
kmeans.fit(X_scaled)

df['Cluster'] = kmeans.labels_
print("\n Répartition des Clusters")
print(df['Cluster'].value_counts())

print("4-Visualisation des Clusters") 
plt.figure(figsize=(12, 7))

# scatter permet d'avoir la barre de couleur
scatter = plt.scatter(df['Close'], df['Volume'], c=df['Cluster'], cmap='viridis', s=10, alpha=0.6)

plt.yscale('log')
plt.xlabel('Prix Close (USD)')
plt.ylabel('Volume')
plt.title(f'Clusters K-Means (k={k}) ', fontsize=14)
plt.colorbar(scatter, label='Numéro de Cluster')
plt.grid(True, which="both", ls="--", linewidth=0.5)
plt.show()