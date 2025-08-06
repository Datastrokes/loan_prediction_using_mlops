import pandas as  pd
import mlflow
import streamlit as st
from data_preprocessing import dataPreeprocessing
import joblib


model=joblib.load("model/model.pkl")




uploaded_file = st.file_uploader("Select a CSV file for prediction", type=["csv"])

if uploaded_file is not None:
    # Correct: Use uploaded_file.name or pass it directly to pandas
    st.success(f"Successfully uploaded: {uploaded_file.name}")

    # Read the file using pandas
    df = pd.read_csv(uploaded_file)


    df=dataPreeprocessing(df)
    df=model.predict(df)
    st.write(df)