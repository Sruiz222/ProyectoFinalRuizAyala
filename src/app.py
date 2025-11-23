# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


st.set_page_config(page_title="Credit Scoring", page_icon="💳", layout="centered")
st.title("Probabilidad de aprobacion de prestamo")

MODEL_PATH = Path("best_model.pkl")


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error("No se encontró best_model.pkl. Entrena el modelo primero (train.py o notebook).")
        st.stop()
    return joblib.load(MODEL_PATH)


model = load_model()

st.write("Ingresa las características de la solicitud:")

fields = {
    "age": st.number_input("Edad", 18, 100, 35, step=1),
    "occupation_status": st.selectbox("Ocupacion", ["Employed", "Self-Employed", "Student"]),
    "years_employed": st.number_input("Años de empleo", 0.0, 60.0, 5.0, step=0.5),
    "annual_income": st.number_input("Ingreso anual", 0, 1_000_000, 50000, step=1000),
    "credit_score": st.number_input("Credit score", 300, 900, 680, step=1),
    "credit_history_years": st.number_input("Años de historial crediticio", 0.0, 50.0, 8.0, step=0.5),
    "savings_assets": st.number_input("Ahorros/activos", 0, 2_000_000, 20000, step=1000),
    "current_debt": st.number_input("Deuda actual", 0, 2_000_000, 5000, step=1000),
    "defaults_on_file": st.number_input("Defaults registrados", 0, 10, 0, step=1),
    "delinquencies_last_2yrs": st.number_input("Moras ultimos 2 años", 0, 20, 0, step=1),
    "derogatory_marks": st.number_input("Marcas derogatorias", 0, 10, 0, step=1),
    "product_type": st.selectbox("Tipo de producto", ["Credit Card", "Line of Credit", "Personal Loan"]),
    "loan_intent": st.selectbox(
        "Proposito del prestamo",
        ["Business", "Debt Consolidation", "Education", "Home Improvement", "Medical", "Personal"],
    ),
    "loan_amount": st.number_input("Monto solicitado", 0, 1_000_000, 20000, step=1000),
    "interest_rate": st.number_input("Tasa de interes", 0.0, 100.0, 12.0, step=0.1),
    "debt_to_income_ratio": st.number_input("DTI", 0.0, 5.0, 0.3, step=0.01),
    "loan_to_income_ratio": st.number_input("Loan to income ratio", 0.0, 5.0, 0.4, step=0.01),
    "payment_to_income_ratio": st.number_input("Pago/ingreso", 0.0, 5.0, 0.2, step=0.01),
}

if st.button("Calcular probabilidad"):
    X_new = pd.DataFrame([fields])
    prob = model.predict_proba(X_new)[0, 1]
    st.metric("Probabilidad de aprobacion", f"{prob*100:.2f}%")
    st.progress(min(prob, 1.0))
