
import pandas as pd
import numpy as np
import argparse
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import streamlit as st
import os

DATA_PATH = 'data/Telco-Customer-Churn.csv'
MODEL_PATH = 'models/churn_model.pkl'

def load_data():
    return pd.read_csv(DATA_PATH)

def preprocess_data(df):
    df = df.dropna()
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
    return df

def train_model():
    df = load_data()
    df = preprocess_data(df)
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))
    joblib.dump((model, scaler), MODEL_PATH)

def run_app():
    st.title("Customer Churn Prediction")
    st.write("Upload customer details to predict churn.")
    uploaded_file = st.file_uploader("Upload CSV", type="csv")
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        model, scaler = joblib.load(MODEL_PATH)
        df_processed = preprocess_data(df)
        X = scaler.transform(df_processed)
        predictions = model.predict(X)
        df['Churn Prediction'] = predictions
        st.write(df)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--app', action='store_true')
    args = parser.parse_args()

    if args.train:
        train_model()
    if args.app:
        run_app()
