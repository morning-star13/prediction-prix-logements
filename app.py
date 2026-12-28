import joblib
import pandas as pd
import streamlit as st

@st.cache_resource          # load the model only once
def charger_modele():
    return joblib.load("modele.joblib")

foret = charger_modele()

st.title("Prédiction du prix des logements")
st.write("Estimation du prix médian d'une zone en Californie (données de 1990).")

revenu = st.slider("Revenu médian (x 10 000 $)", 0.5, 15.0, 3.5)
age = st.slider("Âge médian des logements", 1, 52, 29)
pieces = st.slider("Pièces par logement", 1.0, 14.0, 5.0)
chambres = st.slider("Chambres par logement", 0.5, 3.0, 1.0)
population = st.number_input("Population de la zone", 3, 35000, 1200)
occupants = st.slider("Personnes par logement", 1.0, 9.0, 3.0)
latitude = st.slider("Latitude", 32.5, 42.0, 34.05)
longitude = st.slider("Longitude", -124.3, -114.3, -118.25)

if st.button("Estimer le prix"):
    zone = pd.DataFrame([{
        "MedInc": revenu, "HouseAge": age, "AveRooms": pieces,
        "AveBedrms": chambres, "Population": population,
        "AveOccup": occupants, "Latitude": latitude, "Longitude": longitude,
    }])
    prix = foret.predict(zone)[0] * 100_000
    st.success(f"Prix estimé : {prix:,.0f} $")
    st.caption("Erreur moyenne du modèle : environ 29 800 $")