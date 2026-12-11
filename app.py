import os
import joblib
import pandas as pd
import streamlit as st
from datetime import date

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Kwickbill",
    page_icon="🧾",
    layout="wide"
)

MODEL_PATH = "models/invoice_risk_model.joblib"

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        return None, 0.13, {}

    bundle = joblib.load(MODEL_PATH)

    if isinstance(bundle, dict):
        model = bundle.get("model")
        threshold = float(bundle.get("threshold", 0.13))
        metrics = bundle.get("metrics", {})
    else:
        model = bundle
        threshold = 0.13
        metrics = {}

    return model, threshold, metrics


model, threshold, metrics = load_model()

# ---------------- HEADER ----------------
st.title("🧾 Kwickbill")
st.subheader("Invoice Payment Risk Prediction")
st.caption("Machine-learning based invoice overdue-risk assessment")

st.divider()

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("📊 Model Information")
    st.write("**Algorithm:** Logistic Regression")
    st.write(f"**Decision Threshold:** {threshold}")

    if model is not None:
        st.success("Model loaded successfully")
    else:
        st.error("Model file not found")

    st.divider()
    st.caption(
        "Predictions are experimental and should not "
        "be used as financial decisions."
    )

# ---------------- DASHBOARD ----------------
c1, c2, c3 = st.columns(3)

c1.metric("Project", "Kwickbill")
c2.metric("Model", "Logistic Regression")
c3.metric("Risk Assessment", "Enabled" if model is not None else "Unavailable")

st.divider()

# ---------------- INPUT FORM ----------------
st.header("📝 Enter Invoice Details")

with st.form("invoice_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        customer_city = st.text_input("Customer City", "Ludhiana")
        customer_state = st.text_input("Customer State", "Punjab")
        customer_country = st.selectbox(
            "Customer Country",
            ["India", "USA", "UK", "Canada", "Other"]
        )
        quantity = st.number_input(
            "Quantity", min_value=1, value=2
        )
        unit_price = st.number_input(
            "Unit Price", min_value=0.0, value=1000.0
        )

    with col2:
        discount_percent = st.number_input(
            "Discount (%)", 0.0, 100.0, 5.0
        )
        tax_percent = st.number_input(
            "Tax (%)", 0.0, 100.0, 18.0
        )
        shipping_cost = st.number_input(
            "Shipping Cost", min_value=0.0, value=100.0
        )
        product_category = st.selectbox(
            "Product Category",
            ["Electronics", "Clothing", "Furniture", "Food", "Other"]
        )
        currency = st.selectbox(
            "Currency", ["INR", "USD", "GBP", "EUR"]
        )

    with col3:
        payment_method = st.selectbox(
            "Payment Method",
            ["Bank Transfer", "Credit Card", "Debit Card", "Cash", "UPI"]
        )
        order_channel = st.selectbox(
            "Order Channel",
            ["Online", "Retail", "Wholesale", "Mobile App", "Other"]
        )
        invoice_date = st.date_input(
            "Invoice Date", value=date.today()
        )
        payment_terms = st.selectbox(
            "Payment Terms (Days)",
            [7, 15, 30, 45, 60, 90],
            index=2
        )
        invoice_number = st.text_input(
            "Invoice Reference (Optional)",
            "INV-1001"
        )

    st.info(
        "Do not enter payment status or payment date. "
        "These fields reveal the outcome and are excluded."
    )

    submitted = st.form_submit_button(
        "✨ Predict Payment Risk",
        use_container_width=True,
        type="primary"
    )

# ---------------- PREDICTION ----------------
if submitted:

    if model is None:
        st.error("Model file is missing. Please check the models folder.")

    else:
        try:
            subtotal = quantity * unit_price
            discount_amount = subtotal * discount_percent / 100
            taxable = subtotal - discount_amount
            tax_amount = taxable * tax_percent / 100
            total_amount = taxable + tax_amount + shipping_cost

            input_values = {
                "quantity": quantity,
                "unit_price": unit_price,
                "discount_percent": discount_percent,
                "tax_percent": tax_percent,
                "subtotal": subtotal,
                "discount_amount": discount_amount,
                "tax_amount": tax_amount,
                "shipping_cost": shipping_cost,
                "total_amount": total_amount,
                "invoice_month": invoice_date.month,
                "invoice_weekday": invoice_date.weekday(),
                "payment_terms": payment_terms,
                "customer_city": customer_city,
                "customer_state": customer_state,
                "customer_country": customer_country,
                "product_category": product_category,
                "currency": currency,
                "payment_method": payment_method,
                "order_channel": order_channel
            }

            # Match the exact training feature names when available
            expected_columns = getattr(model, "feature_names_in_", None)

            if expected_columns is not None:
                missing = [
                    col for col in expected_columns
                    if col not in input_values
                ]

                if missing:
                    st.error(
                        "Required model features are missing: "
                        + ", ".join(missing)
                    )
                    st.stop()

                row = pd.DataFrame(
                    [{col: input_values[col] for col in expected_columns}]
                )
            else:
                row = pd.DataFrame([input_values])

            probability = float(model.predict_proba(row)[0, 1])
            predicted = int(probability >= threshold)

            st.divider()
            st.header("📊 Prediction Result")

            left, right = st.columns(2)

            with left:
                st.metric(
                    "Overdue Risk Probability",
                    f"{probability * 100:.2f}%"
                )

            with right:
                if predicted == 1:
                    st.error("⚠️ HIGH RISK")
                    st.write("This invoice may become overdue.")
                else:
                    st.success("✅ LOW RISK")
                    st.write("This invoice is predicted as lower risk.")

            st.progress(max(0.0, min(1.0, probability)))

            st.subheader("Invoice Summary")

            st.write(f"**Invoice Reference:** {invoice_number}")
            st.write(f"**Subtotal:** {subtotal:,.2f} {currency}")
            st.write(f"**Discount:** {discount_amount:,.2f} {currency}")
            st.write(f"**Tax:** {tax_amount:,.2f} {currency}")
            st.write(f"**Total Invoice Amount:** {total_amount:,.2f} {currency}")

            st.caption(
                "Experimental machine-learning prediction. "
                "This result is not a guarantee of future payment behaviour."
            )

        except Exception as e:
            st.error("Prediction could not be completed.")
            st.code(str(e))

# ---------------- FOOTER ----------------
st.divider()
st.caption("Kwickbill | AI-Based Invoice Payment Risk Prediction")
