# Prédiction du prix des logements

Application web qui estime le prix médian des logements d'une zone de Californie.

![Capture de l'application](capture.png)

## Résultats (données de test)

| Modèle | Erreur moyenne | R2 |
|---|---|---|
| Prix moyen (référence) | 79 327 $ | - |
| Régression linéaire | 43 570 $ | 0,64 |
| Random Forest | 29 811 $ | 0,79 |

## Lancer le projet

```
pip install -r requirements.txt
python nettoyage.py
python modele.py
streamlit run app.py
```

## Limites

- Données de 1990, limitées à la Californie
- Prix supérieurs à 500 000 $ exclus, car plafonnés dans les données
- Surapprentissage : erreur de 11 117 $ à l'entraînement contre 29 811 $ au test