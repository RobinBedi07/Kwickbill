import os
import joblib
import pandas as pd
import streamlit as st
from datetime import date, timedelta

st.set_page_config(page_title="Invoice Risk Predictor", page_icon="🧾", layout="wide")

MODEL_PATH = "invoice_risk_model.pkl"

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
.metric-card {background: #f4f6fa; padding: 16px; border-radius: 12px;}
.small-note {color: #64748b; font-size: 0.88rem;}
</style>
""", unsafe_allow_html=True)

st.title("🧾 Invoice Payment Risk Predictor")
st.caption("Machine-learning based invoice overdue-risk assessment")

@st.cache_resource
def load_bundle(path):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.warning("The trained model is not available yet.")
    st.markdown("""
    **First-time setup**
    1. Download `train_invoices.csv` from the same Kaggle invoice dataset used in your notebook.
    2. Put it inside the `data` folder.
    3. Run `python train_model.py` in the project terminal.
    4. Restart this app with `streamlit run app.py`.
    """)
    st.code("pip install -r requirements.txt\npython train_model.py\nstreamlit run app.py", language="bash")
    st.stop()

bundle = load_bundle(MODEL_PATH)
model = bundle
threshold = 0.13
metrics = {}

with st.sidebar:
    st.header("Model information")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Input features:** 14 invoice attributes")
    st.write(f"**Decision threshold:** {threshold:.2f}")
    st.divider()
    st.caption("Model trained from the supplied invoice dataset. Predictions are experimental and should not be used as financial decisions.")

tab_predict, tab_about = st.tabs(["🔍 Predict invoice risk", "📊 Model information"])

with tab_predict:
    st.subheader("Enter invoice details")
    st.write("Fill in the invoice information available when the invoice is created.")
    with st.form("invoice_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            invoice_date = st.date_input("Invoice date", value=date.today())
            quantity = st.number_input("Quantity", min_value=1, value=5, step=1)
            unit_price = st.number_input("Unit price", min_value=0.0, value=1000.0, step=100.0)
            discount_percent = st.number_input("Discount (%)", min_value=0.0, max_value=100.0, value=5.0)
            tax_percent = st.number_input("Tax (%)", min_value=0.0, max_value=100.0, value=18.0)
        with c2:
            shipping_cost = st.number_input("Shipping cost", min_value=0.0, value=250.0, step=50.0)
            customer_country = st.selectbox("Customer country", ["India", "United States", "United Kingdom", "Canada", "Australia", "Germany", "Other"])
            product_category = st.selectbox("Product category", ["Electronics", "Clothing", "Furniture", "Food", "Books", "Other"])
            currency = st.selectbox("Currency", ["INR", "USD", "EUR", "GBP", "CAD", "AUD", "Other"])
            payment_method = st.selectbox("Payment method", ["Bank Transfer", "Credit Card", "Debit Card", "Cash", "PayPal", "Other"])
        with c3:
            order_channel = st.selectbox("Order channel", ["Online", "Retail", "Wholesale", "Mobile App", "Other"])
            payment_terms = st.selectbox("Payment terms", [7, 15, 30, 45, 60, 90], index=2, format_func=lambda x: f"{x} days")
            invoice_number = st.text_input("Invoice reference (optional)", placeholder="INV-1001")
            st.info("Do not enter payment status or payment date. Those fields reveal the outcome and are excluded to prevent data leakage.")
        submitted = st.form_submit_button("✨ Predict payment risk", type="primary", use_container_width=True)

    if submitted:
        subtotal = float(quantity) * float(unit_price)
        discount_amount = subtotal * float(discount_percent) / 100
        taxable = subtotal - discount_amount
        tax_amount = taxable * float(tax_percent) / 100
        total_amount = taxable + tax_amount + float(shipping_cost)
        due_date = invoice_date + timedelta(days=int(payment_terms))
      row = pd.DataFrame([{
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
            }])
        try:
            probability = float(model.predict_proba(row)[0, 1])
            predicted = int(probability >= threshold)
            st.divider()
            st.subheader("Prediction result")
            m1, m2, m3 = st.columns(3)
            m1.metric("Invoice total", f"{total_amount:,.2f} {currency}")
            m2.metric("Overdue risk probability", f"{probability:.1%}")
            m3.metric("Decision threshold", f"{threshold:.0%}")
            if predicted:
                st.error("⚠️ HIGHER OVERDUE-RISK FLAG — this invoice crossed the model's risk threshold.")
            else:
                st.success("✅ LOWER OVERDUE-RISK FLAG — this invoice is below the model's risk threshold.")
            st.progress(min(max(probability, 0.0), 1.0))
            st.caption(f"Invoice ref: {invoice_number or 'Not provided'} | Due date: {due_date:%d %b %Y}")
            st.warning("This is an experimental model output, not a guarantee. The original dataset showed weak predictive signal and low precision; a flagged invoice should be reviewed by a person.")
        except Exception as exc:
            st.exception(exc)

with tab_about:
    st.subheader("Training and evaluation")
    st.write("The app uses Logistic Regression with scaling and one-hot encoding. Input fields are restricted to information available at invoice creation.")
    st.write("The model excludes invoice identifiers, customer personal identifiers, payment status and payment date to reduce memorization and target leakage.")
    if metrics:
        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name, f"{value:.3f}" if isinstance(value, (int, float)) else str(value))
    st.info("The notebook's synthetic dataset had weak predictive relationships. Accuracy alone can be misleading because around 90% of invoices were labeled not overdue. Review precision, recall, F1 and ROC-AUC before interpreting the model.")
    st.markdown("**Project workflow:** Invoice input → Feature engineering → Preprocessing → ML prediction → Risk result.")
