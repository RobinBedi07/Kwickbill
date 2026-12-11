
import os
from datetime import date

import joblib
import pandas as pd
import streamlit as st


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="KwickBill",
    page_icon="🧾",
    layout="wide"
)

st.title("🧾 KwickBill")
st.subheader("AI-Based Invoice Payment Risk Prediction")
st.write(
    "Enter invoice details below to predict the possibility "
    "of late payment."
)


# ---------------- LOAD MODEL ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "invoice_risk_model.joblib"
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Please upload "
        "models/invoice_risk_model.joblib to GitHub."
    )
    st.stop()

try:
    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict):
        st.error("Incorrect model file format. Expected a model bundle.")
        st.stop()

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    metrics = bundle.get("metrics", {})

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()


# ---------------- INPUT FORM ----------------

st.markdown("### Invoice Information")

with st.form("invoice_form"):

    col1, col2 = st.columns(2)

    with col1:
        customer_country = st.text_input(
            "Customer Country",
            placeholder="Enter country"
        )

        product_category = st.text_input(
            "Product Category",
            placeholder="Enter product category"
        )

        currency = st.text_input(
            "Currency",
            placeholder="Example: USD, INR"
        )

        payment_method = st.text_input(
            "Payment Method",
            placeholder="Enter payment method"
        )

        order_channel = st.text_input(
            "Order Channel",
            placeholder="Example: Online, Offline"
        )

        quantity = st.number_input(
            "Quantity",
            min_value=0.0,
            value=1.0,
            step=1.0
        )

        unit_price = st.number_input(
            "Unit Price",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

    with col2:
        discount_percent = st.number_input(
            "Discount Percentage",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0
        )

        tax_percent = st.number_input(
            "Tax Percentage",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0
        )

        shipping_cost = st.number_input(
            "Shipping Cost",
            min_value=0.0,
            value=0.0,
            step=10.0
        )

        total_amount = st.number_input(
            "Total Amount",
            min_value=0.0,
            value=100.0,
            step=10.0
        )

        invoice_date = st.date_input(
            "Invoice Date",
            value=date.today()
        )

        due_date = st.date_input(
            "Due Date",
            value=date.today()
        )

    submitted = st.form_submit_button(
        "Predict Payment Risk",
        use_container_width=True
    )


# ---------------- PREDICTION ----------------

if submitted:

    categorical_values = {
        "customer_country": customer_country,
        "product_category": product_category,
        "currency": currency,
        "payment_method": payment_method,
        "order_channel": order_channel
    }

    if any(not value.strip() for value in categorical_values.values()):
        st.error("Please fill in all five categorical fields.")
        st.stop()

    if due_date < invoice_date:
        st.error("Due Date cannot be earlier than Invoice Date.")
        st.stop()

    invoice_month = invoice_date.month
    invoice_dayofweek = invoice_date.weekday()
    payment_terms_days = (due_date - invoice_date).days

    input_data = {
        "quantity": quantity,
        "unit_price": unit_price,
        "discount_percent": discount_percent,
        "tax_percent": tax_percent,
        "shipping_cost": shipping_cost,
        "total_amount": total_amount,
        "invoice_month": invoice_month,
        "invoice_dayofweek": invoice_dayofweek,
        "payment_terms_days": payment_terms_days,
        "customer_country": customer_country.strip(),
        "product_category": product_category.strip(),
        "currency": currency.strip(),
        "payment_method": payment_method.strip(),
        "order_channel": order_channel.strip()
    }

    # Keep exactly the feature order used during training
    feature_columns = [
        "quantity",
        "unit_price",
        "discount_percent",
        "tax_percent",
        "shipping_cost",
        "total_amount",
        "invoice_month",
        "invoice_dayofweek",
        "payment_terms_days",
        "customer_country",
        "product_category",
        "currency",
        "payment_method",
        "order_channel"
    ]

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    try:
        probability = model.predict_proba(input_df)[0][1]
        prediction = int(probability >= threshold)

        st.markdown("---")
        st.markdown("### Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Overdue Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            if prediction == 1:
                st.error("⚠️ High Risk of Late Payment")
            else:
                st.success("✅ Low Risk of Late Payment")

        st.progress(float(probability))

        st.caption(
            f"Prediction threshold used: {threshold:.2f}"
        )

        st.warning(
            "This is an experimental machine learning prediction, "
            "not a guarantee of actual payment behaviour."
        )

    except Exception as e:
        st.error(f"Prediction failed: {e}")


# ---------------- MODEL INFORMATION ----------------

with st.expander("About the Model"):
    st.write("Algorithm: Logistic Regression")
    st.write(f"Decision Threshold: {threshold:.2f}")

    if metrics:
        st.write("Validation Metrics:")
        st.json(metrics)
