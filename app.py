
import os
import joblib
import pandas as pd
import streamlit as st
from datetime import date

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="KwickBill",
    page_icon="🧾",
    layout="wide"
)

# ---------------- MODEL FILE ----------------
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "invoice_risk_model.pkl"
)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, 0.13

    bundle = joblib.load(MODEL_PATH)

    if isinstance(bundle, dict):
        loaded_model = bundle.get("model")
        threshold = float(bundle.get("threshold", 0.13))
    else:
        loaded_model = bundle
        threshold = 0.13

    return loaded_model, threshold


model, threshold = load_model()

# ---------------- HEADER ----------------
st.title("🧾 KwickBill")
st.subheader("AI-Based Invoice Payment Risk Prediction")
st.write("Predict the possibility of delayed invoice payments.")

st.divider()

# ---------------- DASHBOARD ----------------
col1, col2, col3 = st.columns(3)

col1.metric("Project", "KwickBill")
col2.metric("ML Model", "Logistic Regression")
col3.metric(
    "Model Status",
    "Available" if model is not None else "Missing"
)

if model is None:
    st.error("Model file not found. Check invoice_risk_model.pkl in GitHub.")
    st.stop()

st.success("Trained model loaded successfully!")

st.divider()

# ---------------- INPUT FORM ----------------
st.header("Enter Invoice Details")

with st.form("invoice_form"):

    col1, col2 = st.columns(2)

    with col1:
        customer_city = st.text_input(
            "Customer City", "Ludhiana"
        )
        customer_state = st.text_input(
            "Customer State", "Punjab"
        )
        subtotal = st.number_input(
            "Subtotal", min_value=0.0, value=2000.0
        )
        discount_amount = st.number_input(
            "Discount Amount", min_value=0.0, value=100.0
        )

    with col2:
        tax_amount = st.number_input(
            "Tax Amount", min_value=0.0, value=342.0
        )
        invoice_date = st.date_input(
            "Invoice Date", value=date.today()
        )
        payment_terms = st.selectbox(
            "Payment Terms (Days)", [7, 15, 30, 45, 60, 90]
        )

    submitted = st.form_submit_button(
        "Predict Payment Risk",
        type="primary",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------
if submitted:

    try:
        input_values = {
            "subtotal": subtotal,
            "customer_city": customer_city,
            "tax_amount": tax_amount,
            "customer_state": customer_state,
            "discount_amount": discount_amount,
            "invoice_weekday": invoice_date.weekday(),
            "payment_terms": payment_terms
        }

        expected_columns = getattr(
            model, "feature_names_in_", None
        )

        if expected_columns is not None:
            missing = [
                col for col in expected_columns
                if col not in input_values
            ]

            if missing:
                st.error(
                    "Missing model features: "
                    + ", ".join(missing)
                )
                st.stop()

            row = pd.DataFrame([{
                col: input_values[col]
                for col in expected_columns
            }])
        else:
            row = pd.DataFrame([input_values])

        prediction = model.predict(row)[0]

        st.divider()
        st.header("Prediction Result")

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(row)[0][1] * 100

            st.metric(
                "Overdue Risk Probability",
                f"{probability:.2f}%"
            )
            st.progress(
                max(0.0, min(1.0, probability / 100))
            )

        if prediction == 1:
            st.error("⚠️ HIGH RISK")
            st.write("This invoice may become overdue.")
        else:
            st.success("✅ LOW RISK")
            st.write("This invoice is predicted as lower risk.")

        st.caption(
            "Experimental machine-learning prediction. "
            "Results are not guaranteed."
        )

    except Exception as e:
        st.error("Prediction could not be completed.")
        st.code(str(e))

# ---------------- FOOTER ----------------
st.divider()
st.caption("KwickBill | Invoice Payment Risk Prediction")
