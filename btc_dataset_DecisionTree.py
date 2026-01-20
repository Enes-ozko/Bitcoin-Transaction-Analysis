import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler  
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier, plot_tree 
import seaborn as sns
from sklearn.cluster import KMeans


df = pd.read_csv('btc_1_an.csv')

first_date = pd.to_datetime(df.iloc[0]['Timestamp'], unit='s')
print(f" Le jeu de données commence le: {first_date} ---")

df['Date'] = pd.to_datetime(df['Timestamp'], unit='s')
df.set_index('Date', inplace=True)

df.drop('Timestamp', axis=1, inplace=True)

#création de la cible 
print("Création de la Cible ")
horizon = 10
seuil = 0.001 

df['Prix_Futur'] = df['Close'].shift(-horizon)
df['Variation_Future'] = (df['Prix_Futur'] - df['Close']) / df['Close']

df['Target'] = np.nan 
df.loc[df['Variation_Future'] > seuil, 'Target'] = 1 #Acheter
df.loc[df['Variation_Future'] < -seuil, 'Target'] = 0 #Vendre

#Nettoyage de données
df_clean = df.dropna(subset=['Target'])
print(df_clean.head(5)) 
print(df_clean.tail(5))


features = ['Open', 'High', 'Low', 'Close', 'Volume']
target = 'Target'
X = df_clean[features]
y = df_clean[target].astype(int)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

print(f"Taille du jeu d'entraînement: {len(X_train)} lignes")
print(f"Taille du jeu de test: {len(X_test)} lignes")


start_time = time.time()
model = DecisionTreeClassifier(max_depth=10, random_state=42)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)


print(f"\n Résultat")
print(f"Accuracy Arbre de Décision : {acc * 100:.2f}%")
print("\nVisualisation de l'Arbre de Décision")

model_viz = DecisionTreeClassifier(max_depth=3, random_state=42)
model_viz.fit(X_train, y_train)

plt.figure(figsize=(20, 10))

plot_tree(model_viz, 
          feature_names=features, 
          class_names=['Vendre (0)', 'Acheter (1)'], 
          filled=True, 
          rounded=True, 
          proportion=False,
          fontsize=10)

plt.title("Arbre de Décision - BTC 1 an", fontsize=16)
plt.show()