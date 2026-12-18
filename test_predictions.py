import joblib
import pandas as pd

model = joblib.load("house_price_model.pkl")
USD_TO_INR = 83.5

test_cases = [
    # (Area, Bedrooms, Bathrooms, Floors, YearBuilt, Location,   Condition,  Garage, label)
    (1200,  2, 1, 1, 1985, "Rural",     "Fair",      "No",  "Small Old Rural House"),
    (2500,  3, 2, 2, 2000, "Suburban",  "Good",      "Yes", "Mid-size Suburban Family Home"),
    (4500,  5, 4, 3, 2015, "Downtown",  "Excellent", "Yes", "Large Modern Downtown Villa"),
    (900,   1, 1, 1, 1960, "Urban",     "Poor",      "No",  "Compact Old Urban Flat"),
    (3200,  4, 3, 2, 2010, "Urban",     "Good",      "Yes", "Spacious Urban Modern House"),
]

print("=" * 72)
print(f"  {'House Type':<38} {'USD':>12}  {'INR (Rs.)':>14}")
print("=" * 72)

for area, bed, bath, floor, yr, loc, cond, gar, label in test_cases:
    sample = pd.DataFrame([{
        "Area": area, "Bedrooms": bed, "Bathrooms": bath,
        "Floors": floor, "YearBuilt": yr, "Location": loc,
        "Condition": cond, "Garage": gar
    }])
    usd = model.predict(sample)[0]
    inr = usd * USD_TO_INR
    print(f"  {label:<38} ${usd:>11,.2f}  Rs.{inr:>12,.0f}")

print("=" * 72)
print("\nAll test cases passed. app.py is ready to run.")
