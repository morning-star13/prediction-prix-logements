import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("logements_propres.csv")

X = df.drop(columns="MedHouseVal")   # what the model sees
y = df["MedHouseVal"]                # what it must predict

# 80% to learn, 20% kept hidden to test it
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Baseline: always predict the average price
moyenne = [y_train.mean()] * len(y_test)
print("Erreur sans modèle :", mean_absolute_error(y_test, moyenne) * 100_000, "$")

modele = LinearRegression()
modele.fit(X_train, y_train)          # learning happens here
predictions = modele.predict(X_test)

print("Erreur du modèle :", mean_absolute_error(y_test, predictions) * 100_000, "$")
print("R2 :", r2_score(y_test, predictions))
from sklearn.ensemble import RandomForestRegressor

foret = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
foret.fit(X_train, y_train)

pred_train = foret.predict(X_train)
pred_test = foret.predict(X_test)

print("--- Random Forest ---")
print("Erreur (entraînement) :", mean_absolute_error(y_train, pred_train) * 100_000, "$")
print("Erreur (test) :", mean_absolute_error(y_test, pred_test) * 100_000, "$")
print("R2 (test) :", r2_score(y_test, pred_test))

importances = pd.Series(foret.feature_importances_, index=X.columns)
print(importances.sort_values(ascending=False))
import joblib
joblib.dump(foret, "modele.joblib", compress=3)
print("Modèle enregistré")