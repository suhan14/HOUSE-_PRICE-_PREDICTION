import joblib
import pandas as pd

# Load the saved pipeline
model = joblib.load("best_model.pkl")

# A sample house to predict
sample = pd.DataFrame([{
    "Area": 2500,
    "Bedrooms": 3,
    "Bathrooms": 2,
    "Floors": 2,
    "YearBuilt": 2000,
    "Location": "Suburban",
    "Condition": "Good",
    "Garage": "Yes"
}])

predicted_price = model.predict(sample)[0]
print(f"Predicted House Price: ${predicted_price:,.2f}")
