import streamlit as st
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# Load model
with open("House_Price_Model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("House Price Prediction")

# Inputs
sqft = st.number_input("Square Footage", min_value=300, max_value=10000)
bedrooms = st.slider("Number of Bedrooms", 1, 10)
bathrooms = st.slider("Number of Bathrooms", 1, 10)
year_built = st.number_input("Year Built", min_value=1900, max_value=2025)
lot_size_sqft = st.number_input("Lot Size (in sq ft)", 
                               min_value=500, max_value=200000)

# convert to acres
lot_size = lot_size_sqft / 43560
garage = st.slider("Garage Size", 0, 5)
neigh_quality = st.slider("Neighborhood Quality (1-10)", 1, 10)

# Prediction
if st.button("Predict Price"):

    input_data = np.array([[ 
        sqft,
        bedrooms,
        bathrooms,
        year_built,
        lot_size,
        garage,
        neigh_quality
    ]])

    # Debug (optional)
    st.write("Input Data:", input_data)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    input_data = scaler.transform(input_data)

    prediction = model.predict(input_data)
    prediction = np.expm1(prediction)

    st.success(f"Estimated House Price: ₹ {prediction[0]:,.2f}")