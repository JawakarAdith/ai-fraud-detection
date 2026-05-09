import streamlit as st
import numpy as np
import pickle
from xgboost import XGBClassifier

# Load trained model
model = XGBClassifier()
model.load_model('../models/xgb_fraud_model.json')

st.title("🔍 AI Fraud Detection System")
st.write("Enter transaction details to check if it is fraud or legitimate.")

st.subheader("Transaction Details")

# Input fields
col1, col2 = st.columns(2)

with col1:
    v14 = st.number_input("V14", value=0.0, format="%.4f")
    v17 = st.number_input("V17", value=0.0, format="%.4f")
    v12 = st.number_input("V12", value=0.0, format="%.4f")
    v10 = st.number_input("V10", value=0.0, format="%.4f")
    v11 = st.number_input("V11", value=0.0, format="%.4f")

with col2:
    v4  = st.number_input("V4",  value=0.0, format="%.4f")
    v3  = st.number_input("V3",  value=0.0, format="%.4f")
    v7  = st.number_input("V7",  value=0.0, format="%.4f")
    v2  = st.number_input("V2",  value=0.0, format="%.4f")
    amount = st.number_input("Amount ($)", value=0.0, format="%.2f")

# Predict button
if st.button("Check Transaction"):

    # Prepare input
    features = np.zeros(29)
    features[13] = v14        # V14 index
    features[16] = v17        # V17 index
    features[11] = v12        # V12 index
    features[9]  = v10        # V10 index
    features[10] = v11        # V11 index
    features[3]  = v4         # V4 index
    features[2]  = v3         # V3 index
    features[6]  = v7         # V7 index
    features[1]  = v2         # V2 index
    features[28] = (amount - 88.0) / 250.0  # scaled amount

    # Predict
    prediction = model.predict([features])[0]
    probability = model.predict_proba([features])[0][1]

    # Show result
    st.subheader("Result:")
    if prediction == 1:
        st.error(f"🚨 FRAUD DETECTED — {probability*100:.1f}% confidence")
    else:
        st.success(f"✅ LEGITIMATE — {probability*100:.1f}% confidence")