
import os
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
st.write("Enter invoice details to estimate the possibility of overdue payment.")

# ---------------- MODEL FEATURES ----------------
NUMERIC = [
    "quantity",
    "unit_price",
    "discount_percent",
    "tax_percent",
    "shipping_cost",
    "total_amount",
    "invoice_month",
    "invoice_dayofweek",
    "payment_terms_days"
]

CATEGORICAL = [
    "customer_country",
    "product_category",
    "currency",
    "payment_method",
    "order_channel"
]

FEATURES = NUMERIC + CATEGORICAL

# ---------------- LOAD MODEL ----------------
@st.cache_resource
@st.cache_resource
def load_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    possible_paths = [
        os.path.join(base_dir, "models", "invoice_risk_model.joblib"),
        os.path.join(base_dir, "invoice_risk_model.pkl"),
        os.path.join(base_dir, "invoice_risk_model.joblib")
    ]

    model_path = next(
        (path for path in possible_paths if os.path.isfile(path)),
        None
    )

    if model_path is None:
        raise FileNotFoundError("Trained model file not found.")

    bundle = joblib.load(model_path)

    if not isinstance(bundle, dict):
        raise ValueError("Saved file is not a model bundle.")

    required_keys = ["model", "threshold", "features"]
    missing_keys = [key for key in required_keys if key not in bundle]

    if missing_keys:
        raise ValueError(f"Model bundle is missing keys: {missing_keys}")

    if list(bundle["features"]) != FEATURES:
        raise ValueError("Model feature mismatch. Please retrain the model.")

    return bundle

    if not isinstance(bundle, dict):
        raise ValueError(
            "The saved file is not a model bundle. "
            "Please upload the correct trained model."
        )

    required_keys = ["model", "threshold", "features"]

    missing_keys = [
        key for key in required_keys if key not in bundle
    ]

    if missing_keys:
        raise ValueError(
            f"Model bundle is missing keys: {missing_keys}"
        )

    saved_features = list(bundle["features"])

    if saved_features != FEATURES:
        raise ValueError(
            "Model feature mismatch. Please retrain the model "
            "using the current train_model.py and upload the "
            "new models/invoice_risk_model.joblib file."
        )

    return bundle


try:
    bundle = load_model()
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    metrics = bundle.get("metrics", {})

    st.success("Trained model loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ---------------- MODEL INFORMATION ----------------
with st.expander("Model Information"):
    st.write("Algorithm: Logistic Regression")
    st.write(f"Decision Threshold: {threshold:.2f}")

    if metrics:
        st.write("Validation Metrics")
        st.json(metrics)

# ---------------- INPUT FORM ----------------
st.header("Enter Invoice Details")

with st.form("invoice_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Product & Amount")

        quantity = st.number_input(
            "Quantity", min_value=0.0, value=1.0
        )

        unit_price = st.number_input(
            "Unit Price", min_value=0.0, value=100.0
        )

        discount_percent = st.number_input(
            "Discount Percent",
            min_value=0.0,
            max_value=100.0,
            value=0.0
        )

        tax_percent = st.number_input(
            "Tax Percent",
            min_value=0.0,
            max_value=100.0,
            value=0.0
        )

        shipping_cost = st.number_input(
            "Shipping Cost", min_value=0.0, value=0.0
        )

        total_amount = st.number_input(
            "Total Amount", min_value=0.0, value=100.0
        )

    with col2:
        st.subheader("Customer & Payment")

        customer_country = st.text_input(
            "Customer Country", value="USA"
        )

        product_category = st.text_input(
            "Product Category", value="Electronics"
        )

        currency = st.text_input(
            "Currency", value="USD"
        )

        payment_method = st.text_input(
            "Payment Method", value="Credit Card"
        )

        order_channel = st.text_input(
            "Order Channel", value="Online"
        )

    st.subheader("Invoice Timing")

    col3, col4, col5 = st.columns(3)

    with col3:
        invoice_month = st.number_input(
            "Invoice Month",
            min_value=1,
            max_value=12,
            value=6
        )

    with col4:
        invoice_dayofweek = st.number_input(
            "Invoice Day of Week (0=Monday)",
            min_value=0,
            max_value=6,
            value=0
        )

    with col5:
        payment_terms_days = st.number_input(
            "Payment Terms (Days)",
            min_value=0,
            value=30
        )

    submitted = st.form_submit_button(
        "Predict Payment Risk",
        use_container_width=True
    )

# ---------------- PREDICTION ----------------
if submitted:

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

    input_df = pd.DataFrame(
        [input_data],
        columns=FEATURES
    )

    try:
        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        prediction = int(probability >= threshold)

        st.divider()
        st.header("Prediction Result")

        st.metric(
            "Overdue Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(
            max(0.0, min(1.0, probability))
        )

        if prediction == 1:
            st.error("⚠️ High Risk: Invoice may become overdue.")
        else:
            st.success("✅ Low Risk: Invoice is less likely to become overdue.")

        st.caption(
            "This is an experimental prediction, not a guarantee "
            "of actual payment behaviour."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("KwickBill | AI-Based Invoice Payment Risk Prediction")
