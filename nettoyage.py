from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt

df = fetch_california_housing(as_frame=True).frame
print("Avant :", len(df))

print("Valeurs manquantes :", df.isna().sum().sum())

# Keep only rows with realistic values
df = df[df["MedHouseVal"] < 5]    # remove capped prices
df = df[df["AveOccup"] < 10]      # remove impossible occupancy
df = df[df["AveRooms"] < 15]      # remove extreme room counts
print("Après :", len(df))

# How strongly each column is linked to the price (-1 to 1)
print(df.corr()["MedHouseVal"].sort_values(ascending=False))

df.plot.scatter(x="MedInc", y="MedHouseVal", alpha=0.1)
plt.xlabel("Revenu médian (x 10 000 $)")
plt.ylabel("Prix médian (x 100 000 $)")
plt.show()

df.to_csv("logements_propres.csv", index=False)
