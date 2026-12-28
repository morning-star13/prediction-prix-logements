from sklearn.datasets import fetch_california_housing
import matplotlib.pyplot as plt

df = fetch_california_housing(as_frame=True).frame

print(df.shape)         # number of rows and columns
print(df.head())        # first 5 rows
print(df.describe())    # min, max and average of each column

df["MedHouseVal"].hist(bins=50)
plt.xlabel("Prix médian (x 100 000 $)")
plt.ylabel("Nombre de zones")
plt.show()