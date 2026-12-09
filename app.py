"""Streamlit demo: check a single transaction or upload a CSV and get fraud predictions."""
import joblib, pandas as pd, streamlit as st
from fraud_utils import clean, add_features, FEATURES

st.set_page_config(page_title="Iraq Payment Fraud Detector", page_icon="🛡️", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("fraud_model.joblib")

model = load_model()
feat_cols = [c for c in model.feature_names_in_]

def predict(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Transaction_ID" not in df:
        df.insert(0, "Transaction_ID", [f"ROW-{i+1}" for i in range(len(df))])
    prepared = add_features(clean(df, drop_duplicates=False))
    proba = model.predict_proba(prepared[feat_cols])[:, 1]
    out = df[["Transaction_ID"]].copy()
    out["Fraud_Probability"] = proba.round(3)
    out["Is_Fraud"] = (proba >= 0.5).astype(int)
    return out

st.title("🛡️ Smart Fraud Detection – Iraqi Electronic Payments")
st.caption("Hackathon Track 2 · Logistic Regression with balanced class weights, trained on the provided dataset.")
tab1, tab2 = st.tabs(["Check one transaction", "Upload a CSV"])

with tab1:
    c1, c2, c3 = st.columns(3)
    city = c1.selectbox("City", ["Baghdad", "Erbil", "Basra", "Najaf", "Karbala", "Nineveh", "Sulaymaniyah"])
    pay = c1.selectbox("Payment method", ["MasterCard_Rafidain", "QiCard", "ZainCash", "FIB_Card", "AsiaHawala"])
    merch = c1.selectbox("Merchant category", ["Supermarket", "Telecom_Recharge", "Fuel_Station", "Online_Shopping", "Electronics", "Restaurant", "Travel_Booking"])
    device = c2.selectbox("Device", ["Android", "iOS", "POS_Terminal", "Web_Browser"])
    hour = c2.slider("Hour of day", 0, 23, 14)
    foreign = c2.checkbox("Foreign IP address")
    amount = c3.number_input("Amount (IQD)", min_value=1000, max_value=50_000_000, value=150_000, step=5_000)
    dist = c3.number_input("Distance from home (km)", min_value=0.0, max_value=3000.0, value=8.0)
    txn = c3.number_input("Transactions in the last hour", min_value=0, max_value=30, value=1)
    age = c3.number_input("Account age (days)", min_value=0, max_value=10_000, value=900)
    if st.button("Check transaction", type="primary"):
        row = pd.DataFrame([dict(City=city, Payment_Method=pay, Merchant_Category=merch, Device_Type=device,
                                 Hour_of_Day=hour, Amount_IQD=amount, Distance_From_Home_km=dist,
                                 Tx_Count_Last_1H=txn, Account_Age_Days=age, Is_Foreign_IP=int(foreign))])
        res = predict(row).iloc[0]
        st.metric("Fraud probability", f"{res.Fraud_Probability:.1%}")
        (st.error if res.Is_Fraud else st.success)("🚨 Suspicious – flag for review" if res.Is_Fraud else "✅ Looks normal")

with tab2:
    st.write("Upload a CSV with the dataset's columns (`City`, `Payment_Method`, `Merchant_Category`, `Device_Type`, `Hour_of_Day`, `Amount_IQD`, `Distance_From_Home_km`, `Tx_Count_Last_1H`, `Account_Age_Days`, `Is_Foreign_IP`; optional `Transaction_ID`). Messy spellings and bad values are cleaned automatically.")
    up = st.file_uploader("CSV file", type="csv")
    if up:
        raw = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            res = predict(raw)
            st.write(f"**{res.Is_Fraud.sum()}** of {len(res)} transactions flagged ({res.Is_Fraud.mean():.1%})")
            st.dataframe(res.sort_values("Fraud_Probability", ascending=False), use_container_width=True)
            st.download_button("Download predictions", res[["Transaction_ID", "Is_Fraud"]].to_csv(index=False), "predictions.csv")
