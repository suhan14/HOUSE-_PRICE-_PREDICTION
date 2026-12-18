# =============================================================================
# House Price Prediction System - Streamlit Web Application
# =============================================================================
# Run this app with:  streamlit run app.py
# =============================================================================

import streamlit as st
import pandas as pd
import joblib
import os

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="centered"
)

# =============================================================================
# CUSTOM CSS - Clean, Modern Styling
# =============================================================================

st.markdown("""
    <style>
        /* Main background */
        .main { background-color: #f5f7fa; }

        /* Title styling */
        .main-title {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1a3c5e;
            text-align: center;
            margin-bottom: 0.2rem;
        }

        /* Subtitle */
        .subtitle {
            font-size: 1rem;
            color: #5a6a7a;
            text-align: center;
            margin-bottom: 1.5rem;
        }

        /* Section header */
        .section-header {
            font-size: 1.1rem;
            font-weight: 600;
            color: #1a3c5e;
            border-left: 4px solid #3b82f6;
            padding-left: 10px;
            margin-top: 1.2rem;
            margin-bottom: 0.6rem;
        }

        /* Result box */
        .result-box {
            background: linear-gradient(135deg, #1a3c5e, #2563eb);
            border-radius: 12px;
            padding: 28px 20px;
            text-align: center;
            margin-top: 1.5rem;
        }
        .result-label {
            color: #bfdbfe;
            font-size: 1rem;
            margin-bottom: 6px;
        }
        .result-price {
            color: #ffffff;
            font-size: 2.4rem;
            font-weight: 800;
            letter-spacing: 1px;
        }

        /* Info card */
        .info-card {
            background: #eef4ff;
            border: 1px solid #bfdbfe;
            border-radius: 8px;
            padding: 14px 18px;
            font-size: 0.88rem;
            color: #374151;
            margin-top: 1rem;
        }

        /* Divider */
        hr { border: none; border-top: 1px solid #e2e8f0; margin: 1.2rem 0; }
    </style>
""", unsafe_allow_html=True)

# =============================================================================
# TITLE AND DESCRIPTION
# =============================================================================

st.markdown('<div class="main-title">🏠 House Price Prediction System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">'
    'Enter the details of a house below and click <strong>Predict House Price</strong> '
    'to get an instant price estimate powered by Machine Learning.'
    '</div>',
    unsafe_allow_html=True
)
st.markdown("<hr>", unsafe_allow_html=True)

# =============================================================================
# LOAD THE SAVED MODEL
# =============================================================================

MODEL_FILE = "house_price_model.pkl"

@st.cache_resource
def load_model():
    """Load the trained pipeline from disk. Cached so it loads only once."""
    if not os.path.exists(MODEL_FILE):
        return None
    return joblib.load(MODEL_FILE)

model = load_model()

# Show an error and stop if the model file is missing
if model is None:
    st.error(
        f"Model file **'{MODEL_FILE}'** not found.  \n"
        "Please run `train_model.py` first to train and save the model."
    )
    st.stop()

# =============================================================================
# INPUT FORM
# =============================================================================

st.markdown('<div class="section-header">Property Details</div>', unsafe_allow_html=True)

# --- Row 1: Area and Year Built ---
col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "Area (square feet)",
        min_value=100,
        max_value=20000,
        value=2000,
        step=50,
        help="Total built-up area of the house in square feet."
    )

with col2:
    year_built = st.number_input(
        "Year Built",
        min_value=1800,
        max_value=2024,
        value=2000,
        step=1,
        help="The year the house was constructed."
    )

# --- Row 2: Bedrooms and Bathrooms ---
col3, col4 = st.columns(2)

with col3:
    bedrooms = st.number_input(
        "Number of Bedrooms",
        min_value=1,
        max_value=20,
        value=3,
        step=1
    )

with col4:
    bathrooms = st.number_input(
        "Number of Bathrooms",
        min_value=1,
        max_value=20,
        value=2,
        step=1
    )

# --- Row 3: Floors ---
floors = st.number_input(
    "Number of Floors",
    min_value=1,
    max_value=10,
    value=1,
    step=1
)

st.markdown('<div class="section-header">Location & Condition</div>', unsafe_allow_html=True)

# --- Row 4: Location and Condition ---
col5, col6 = st.columns(2)

with col5:
    location = st.selectbox(
        "Location",
        options=["Downtown", "Rural", "Suburban", "Urban"],
        help="Neighborhood type of the property."
    )

with col6:
    condition = st.selectbox(
        "House Condition",
        options=["Excellent", "Fair", "Good", "Poor"],
        help="Overall physical condition of the house."
    )

# --- Row 5: Garage ---
garage = st.selectbox(
    "Garage Available?",
    options=["Yes", "No"],
    help="Whether the property has a parking garage."
)

# =============================================================================
# INPUT VALIDATION
# =============================================================================

def validate_inputs():
    """Return a list of validation error messages, or empty list if all valid."""
    errors = []
    if area < 100:
        errors.append("Area must be at least 100 sq ft.")
    if bedrooms < 1:
        errors.append("There must be at least 1 bedroom.")
    if bathrooms < 1:
        errors.append("There must be at least 1 bathroom.")
    if year_built > 2024:
        errors.append("Year Built cannot be in the future.")
    return errors

# =============================================================================
# PREDICT BUTTON
# =============================================================================

st.markdown("<hr>", unsafe_allow_html=True)
predict_clicked = st.button("Predict House Price", use_container_width=True, type="primary")

if predict_clicked:
    errors = validate_inputs()

    if errors:
        # Show all validation errors
        for err in errors:
            st.error(f"Input Error: {err}")
    else:
        # Build the input DataFrame using the EXACT column order from training
        input_data = pd.DataFrame([{
            "Area":      area,
            "Bedrooms":  bedrooms,
            "Bathrooms": bathrooms,
            "Floors":    floors,
            "YearBuilt": year_built,
            "Location":  location,
            "Condition": condition,
            "Garage":    garage
        }])

        # Run prediction through the saved pipeline (preprocessor + model)
        predicted_usd = model.predict(input_data)[0]

        # Convert USD to Indian Rupees (1 USD ~ 83.5 INR)
        USD_TO_INR = 83.5
        predicted_inr = predicted_usd * USD_TO_INR

        # Display the result
        st.markdown(
            f"""
            <div class="result-box">
                <div class="result-label">Estimated House Price</div>
                <div class="result-price">&#8377; {predicted_inr:,.0f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Show a breakdown card
        st.markdown(
            f"""
            <div class="info-card">
                <strong>Prediction Details</strong><br>
                &bull; Base value (USD): ${predicted_usd:,.2f}<br>
                &bull; Conversion rate: 1 USD = &#8377;{USD_TO_INR}<br>
                &bull; Final estimate (INR): &#8377; {predicted_inr:,.0f}<br>
                &bull; Model used: Linear Regression Pipeline
            </div>
            """,
            unsafe_allow_html=True
        )

# =============================================================================
# FOOTER
# =============================================================================

st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    '<p style="text-align:center; color:#94a3b8; font-size:0.82rem;">'
    'House Price Prediction System &nbsp;|&nbsp; Built with Streamlit &amp; Scikit-learn'
    '</p>',
    unsafe_allow_html=True
)
