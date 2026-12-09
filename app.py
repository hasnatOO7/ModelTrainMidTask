import streamlit as st
import numpy as np
import pandas as pd
import pickle

st.set_page_config(page_title="Sales Prediction App", page_icon="📺")
st.title("📺 End-to-End Advertising Sales Prediction")

# Load Dataset & Pre-Trained Model
df = pd.read_csv("Advertising.csv")
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

if st.checkbox("Show Dataset Preview"):
    st.dataframe(df.head())

st.subheader("Enter Advertising Budget ($):")
tv = st.number_input("TV Budget ($)", min_value=0.0, value=150.0, step=10.0)
radio = st.number_input("Radio Budget ($)", min_value=0.0, value=25.0, step=5.0)
newspaper = st.number_input("Newspaper Budget ($)", min_value=0.0, value=20.0, step=5.0)

if st.button("Predict Sales"):
    prediction = model.predict(np.array([[tv, radio, newspaper]]))[0]
    st.success(f"Estimated Sales: **{prediction:.2f} units**")
