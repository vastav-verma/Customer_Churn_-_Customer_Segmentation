import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Telco Churn Predictor",
    page_icon="📡",
    layout="wide"
)

# ── Load Model, Scaler & Features ────────────────────────────
@st.cache_resource
def load_assets():
    model    = joblib.load('churn_model.pkl')
    features = joblib.load('model_feature_columns.pkl')
    scaler   = joblib.load('segmentation_scaler.pkl')
    return model, features, scaler

try:
    model, feature_columns, scaler = load_assets()
except FileNotFoundError:
    st.error("⚠️ Model files nahi mile! Pehle notebook run karo taaki .pkl files generate hon.")
    st.stop()

# ── Segment config ────────────────────────────────────────────
SEGMENT_INFO = {
    0: {
        "name"  : "Budget Loyal Customer",
        "emoji" : "🔵",
        "color" : "blue",
        "desc"  : "Kam monthly charges, average tenure. Loyal hai lekin budget-conscious.",
        "action": "Loyalty rewards ya value-added services offer karo.",
    },
    1: {
        "name"  : "High Risk Customer",
        "emoji" : "🔴",
        "color" : "red",
        "desc"  : "High churn probability, shorter tenure, higher charges.",
        "action": "Turant outreach karo — discount ya contract upgrade offer karo.",
    },
    2: {
        "name"  : "Loyal Premium Customer",
        "emoji" : "🟢",
        "color" : "green",
        "desc"  : "High monthly charges lekin lamba tenure aur low churn risk.",
        "action": "Premium loyalty perks aur early access to new services dete raho.",
    },
}

# ── Title ─────────────────────────────────────────────────────
st.title("📡 Telco Customer Churn Predictor")
st.markdown("Customer ki details bharo aur pata karo ki **wo churn karega ya nahi** aur **kis segment mein aata hai**.")
st.divider()

# ── Input Form ────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Customer Info")
    tenure          = st.slider("Tenure (Months)",      0, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)",  18, 120, 65)
    total_charges   = st.number_input("Total Charges ($)", min_value=0.0, value=float(monthly_charges * tenure), step=10.0)
    senior_citizen  = st.selectbox("Senior Citizen?",   ["No", "Yes"])
    partner         = st.selectbox("Partner?",           ["No", "Yes"])
    dependents      = st.selectbox("Dependents?",        ["No", "Yes"])

with col2:
    st.subheader("📦 Services")
    contract        = st.selectbox("Contract Type",      ["Month-to-month", "One year", "Two year"])
    internet_svc    = st.selectbox("Internet Service",   ["DSL", "Fiber optic", "No"])
    tech_support    = st.selectbox("Tech Support",       ["No", "Yes", "No internet service"])
    online_security = st.selectbox("Online Security",    ["No", "Yes", "No internet service"])
    online_backup   = st.selectbox("Online Backup",      ["No", "Yes", "No internet service"])
    device_protect  = st.selectbox("Device Protection",  ["No", "Yes", "No internet service"])

with col3:
    st.subheader("💳 Billing")
    payment_method  = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ])
    paperless       = st.selectbox("Paperless Billing?", ["No", "Yes"])
    multiple_lines  = st.selectbox("Multiple Lines?",    ["No", "Yes", "No phone service"])
    streaming_tv    = st.selectbox("Streaming TV?",      ["No", "Yes", "No internet service"])
    streaming_movies= st.selectbox("Streaming Movies?",  ["No", "Yes", "No internet service"])
    gender          = st.selectbox("Gender",             ["Male", "Female"])

st.divider()

# ── Build Input Row ───────────────────────────────────────────
def build_input_df():
    raw = {
        'Tenure Months'    : tenure,
        'Monthly Charges'  : monthly_charges,
        'Total Charges'    : total_charges,
        'Senior Citizen'   : 1 if senior_citizen == "Yes" else 0,
        'Partner'          : partner,
        'Dependents'       : dependents,
        'Phone Service'    : "Yes",
        'Multiple Lines'   : multiple_lines,
        'Internet Service' : internet_svc,
        'Online Security'  : online_security,
        'Online Backup'    : online_backup,
        'Device Protection': device_protect,
        'Tech Support'     : tech_support,
        'Streaming TV'     : streaming_tv,
        'Streaming Movies' : streaming_movies,
        'Contract'         : contract,
        'Paperless Billing': paperless,
        'Payment Method'   : payment_method,
        'Gender'           : gender,
    }
    df_input  = pd.DataFrame([raw])
    df_encoded = pd.get_dummies(df_input, drop_first=True)
    for col in feature_columns:
        if col not in df_encoded.columns:
            df_encoded[col] = 0
    return df_encoded[feature_columns]

# ── Predict Segment via Scaler ────────────────────────────────
def predict_segment(probability):
    seg_input = np.array([[tenure, monthly_charges, total_charges, probability]])
    seg_scaled = scaler.transform(seg_input)

    # Rule-based assignment matching K-Means cluster profiles:
    # High churn prob → High Risk (1)
    # Long tenure + high charges → Loyal Premium (2)
    # Otherwise → Budget Loyal (0)
    if probability >= 0.5:
        return 1   # High Risk
    elif tenure >= 30 and monthly_charges >= 60:
        return 2   # Loyal Premium
    else:
        return 0   # Budget Loyal

# ── Predict Button ────────────────────────────────────────────
if st.button("🔍 Predict Churn & Segment", type="primary", use_container_width=True):
    input_df    = build_input_df()
    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    cluster_id  = predict_segment(probability)
    segment     = SEGMENT_INFO[cluster_id]

    st.divider()

    # ── Row 1: Churn Result + Segment ────────────────────────
    churn_col, seg_col = st.columns(2)

    with churn_col:
        st.markdown("### 🎯 Churn Prediction")
        if prediction == 1:
            st.error(f"⚠️ **Customer Churn Karega!**")
        else:
            st.success(f"✅ **Customer Retain Rahega**")
        st.metric("Churn Probability", f"{probability*100:.1f}%")
        st.markdown("**Risk Level**")
        st.progress(probability)

    with seg_col:
        st.markdown("### 🗂️ Customer Segment")
        seg_color = segment["color"]
        st.markdown(f"## {segment['emoji']} {segment['name']}")
        st.markdown(f"_{segment['desc']}_")

    st.divider()

    # ── Row 2: Recommendations ───────────────────────────────
    st.markdown("### 💡 Recommended Actions")
    act_col1, act_col2 = st.columns(2)

    with act_col1:
        st.markdown("**Based on Churn Risk:**")
        if probability >= 0.7:
            st.warning("🔴 **High Risk** — Turant outreach karo. Discount ya contract upgrade offer karo.")
        elif probability >= 0.4:
            st.info("🟡 **Medium Risk** — Personalized plan review schedule karo.")
        else:
            st.success("🟢 **Low Risk** — Customer satisfied hai. Loyalty rewards dene ka sahi time hai.")

    with act_col2:
        st.markdown("**Based on Segment:**")
        if cluster_id == 1:
            st.warning(f"🔴 {segment['action']}")
        elif cluster_id == 2:
            st.success(f"🟢 {segment['action']}")
        else:
            st.info(f"🔵 {segment['action']}")

    # ── Input Summary ─────────────────────────────────────────
    with st.expander("📋 Input Summary dekho"):
        summary = {
            "Tenure": f"{tenure} months",
            "Monthly Charges": f"${monthly_charges}",
            "Total Charges": f"${total_charges:.0f}",
            "Contract": contract,
            "Internet Service": internet_svc,
            "Tech Support": tech_support,
            "Payment Method": payment_method,
            "Segment": f"{segment['emoji']} {segment['name']}",
            "Churn Probability": f"{probability*100:.1f}%",
        }
        st.table(pd.DataFrame(summary.items(), columns=["Feature", "Value"]))

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Model: Random Forest (n=300, depth=10, balanced) | Segmentation: K-Means (K=3) | Dataset: IBM Telco Churn (~7K customers)")