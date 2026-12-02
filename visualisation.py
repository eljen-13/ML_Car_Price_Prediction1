
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv("data/dataset_voitures_tunisie.csv")

os.makedirs("figures", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Distribution des prix
plt.figure(figsize=(9, 5))
sns.histplot(df["price_dt"], bins=10, kde=True)
plt.title("Distribution des prix des voitures")
plt.xlabel("Prix (DT)")
plt.ylabel("Nombre de voitures")
plt.tight_layout()
plt.savefig("figures/01_distribution_prix.png", dpi=150)
plt.close()

# 2. Prix selon l'annee
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="year", y="price_dt", hue="transmission")
plt.title("Relation entre l'annee et le prix")
plt.xlabel("Annee")
plt.ylabel("Prix (DT)")
plt.tight_layout()
plt.savefig("figures/02_annee_prix.png", dpi=150)
plt.close()

# 3. Relation entre kilometrage et prix
plt.figure(figsize=(9, 5))
sns.scatterplot(data=df, x="mileage_km", y="price_dt", hue="fuel")
plt.title("Relation entre le kilometrage et le prix")
plt.xlabel("Kilometrage (km)")
plt.ylabel("Prix (DT)")
plt.tight_layout()
plt.savefig("figures/03_kilometrage_prix.png", dpi=150)
plt.close()

# 4. Nombre d'annonces par carburant
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="fuel", order=df["fuel"].value_counts().index)
plt.title("Repartition des voitures par carburant")
plt.xlabel("Carburant")
plt.ylabel("Nombre d'annonces")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("figures/04_repartition_carburant.png", dpi=150)
plt.close()

print("Les 4 graphiques ont ete enregistres dans le dossier figures.")
