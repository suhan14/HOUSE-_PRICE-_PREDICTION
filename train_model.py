# =============================================================================
# House Price Prediction — Model Training Script
# =============================================================================
# Libraries used:
#   pandas    → load and manipulate the dataset
#   numpy     → numerical operations
#   sklearn   → preprocessing, pipeline, models, evaluation
#   joblib    → save the trained model to disk
# =============================================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =============================================================================
# STEP 1 — Load the Dataset
# =============================================================================

print("=" * 60)
print("  House Price Prediction - Model Training")
print("=" * 60)

# Read the CSV file into a pandas DataFrame
df = pd.read_csv("House Price Prediction Dataset.csv")

print(f"\n[1] Dataset loaded successfully.")
print(f"    Shape: {df.shape[0]} rows x {df.shape[1]} columns")

# =============================================================================
# STEP 2 — Remove the Id Column
# =============================================================================

# 'Id' is just a row identifier — it has no predictive value
df = df.drop(columns=["Id"])

print(f"\n[2] 'Id' column removed.")
print(f"    Remaining columns: {df.columns.tolist()}")

# =============================================================================
# STEP 3 — Separate Features (X) and Target Variable (y)
# =============================================================================

# X → all columns except 'Price'  (input features)
# y → 'Price' column               (what we want to predict)
X = df.drop(columns=["Price"])
y = df["Price"]

print(f"\n[3] Features (X) and target (y) separated.")
print(f"    Input features : {X.columns.tolist()}")
print(f"    Target variable: Price")

# =============================================================================
# STEP 4 — Identify Categorical and Numerical Columns
# =============================================================================

# Categorical columns → text values that need to be encoded into numbers
categorical_cols = ["Location", "Condition", "Garage"]

# Numerical columns → already numeric, no encoding needed
numerical_cols = ["Area", "Bedrooms", "Bathrooms", "Floors", "YearBuilt"]

print(f"\n[4] Column types identified.")
print(f"    Categorical : {categorical_cols}")
print(f"    Numerical   : {numerical_cols}")

# =============================================================================
# STEP 5 — Build a ColumnTransformer + Pipeline for Preprocessing
# =============================================================================

# OneHotEncoder converts each category into binary (0/1) columns.
# Example: Location = ['Downtown','Rural','Suburban','Urban']
#          becomes 4 binary columns, one per category.
#
# handle_unknown='ignore' → silently ignores any unseen categories at predict time
# sparse_output=False     → returns a regular numpy array (easier to work with)

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

# ColumnTransformer applies different transformations to different columns:
#   - 'onehot' encoder  → applied to categorical columns only
#   - remainder='passthrough' → numerical columns are passed through unchanged
preprocessor = ColumnTransformer(
    transformers=[
        ("onehot", encoder, categorical_cols)
    ],
    remainder="passthrough"   # keep numerical columns as-is
)

print(f"\n[5] Preprocessing pipeline defined.")
print(f"    OneHotEncoder will be applied to: {categorical_cols}")

# =============================================================================
# STEP 6 — Split Dataset into Training and Testing Sets (80:20)
# =============================================================================

# 80% of data → used to train the models
# 20% of data → used to evaluate (test) how well models generalise
# random_state=42 → ensures the split is reproducible every run

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print(f"\n[6] Dataset split into train / test sets (80:20).")
print(f"    Training samples : {X_train.shape[0]}")
print(f"    Testing  samples : {X_test.shape[0]}")

# =============================================================================
# STEP 7 — Train Both Models using Pipelines
# =============================================================================
# A Pipeline chains preprocessing + model into a single object.
# This guarantees the same encoding is applied consistently to both
# training data and future (test/prediction) data.

# --- Model 1: Linear Regression ---
# Fits a straight-line (hyperplane) relationship between features and price.
# Fast and interpretable; a good baseline to compare against.

lr_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

lr_pipeline.fit(X_train, y_train)
print(f"\n[7] Models trained.")
print(f"    [OK] Linear Regression trained.")

# --- Model 2: Random Forest Regressor ---
# Builds many decision trees and averages their predictions.
# Handles non-linear relationships and categorical interactions well.
# n_estimators=100  → 100 trees in the forest
# random_state=42   → reproducible results

rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(n_estimators=100, random_state=42))
])

rf_pipeline.fit(X_train, y_train)
print(f"    [OK] Random Forest Regressor trained.")

# =============================================================================
# STEP 8 — Evaluate Both Models: MAE, RMSE and R² Score
# =============================================================================

def evaluate_model(name, pipeline, X_test, y_test):
    """
    Generates predictions and prints three evaluation metrics:
      MAE  → Mean Absolute Error       (average dollar error; lower is better)
      RMSE → Root Mean Squared Error   (penalises large errors; lower is better)
      R²   → Coefficient of Determination (1.0 = perfect; higher is better)
    """
    y_pred = pipeline.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"\n  {'-'*40}")
    print(f"  Model : {name}")
    print(f"  {'-'*40}")
    print(f"  MAE   : ${mae:,.2f}")
    print(f"  RMSE  : ${rmse:,.2f}")
    print(f"  R2    : {r2:.4f}  ({r2 * 100:.2f}% variance explained)")

    return {"name": name, "pipeline": pipeline, "mae": mae, "rmse": rmse, "r2": r2}

print(f"\n[8] Model Evaluation on Test Set:")

lr_results = evaluate_model("Linear Regression",      lr_pipeline, X_test, y_test)
rf_results = evaluate_model("Random Forest Regressor", rf_pipeline, X_test, y_test)

# =============================================================================
# STEP 9 — Select the Better-Performing Model (based on R² Score)
# =============================================================================

# A higher R² means the model explains more of the variance in house prices.
# We pick the model with the highest R² on the unseen test set.

best = lr_results if lr_results["r2"] >= rf_results["r2"] else rf_results
best_pipeline = best["pipeline"]

print(f"\n[9] Model Selection:")
print(f"    Winner   : {best['name']}")
print(f"    R2 Score : {best['r2']:.4f}")
print(f"    MAE      : ${best['mae']:,.2f}")
print(f"    RMSE     : ${best['rmse']:,.2f}")

# =============================================================================
# STEP 10 — Save the Best Model using Joblib
# =============================================================================

# joblib serialises the entire Pipeline (preprocessor + model) into one file.
# When loading it later for predictions, no extra setup is needed.

model_filename = "house_price_model.pkl"
joblib.dump(best_pipeline, model_filename)

print(f"\n[10] Best model saved to '{model_filename}'")
print(f"\n{'=' * 60}")
print(f"  Training complete! Use '{model_filename}' for predictions.")
print(f"{'=' * 60}\n")
