"""Shared cleaning + feature code for the Iraq payment-fraud project (Track 2).
Used by the notebook, the Streamlit app and the submission script so that
training and inference apply *exactly* the same cleaning rules."""
import numpy as np
import pandas as pd

NUM_COLS = ["Hour_of_Day", "Amount_IQD", "Distance_From_Home_km",
            "Tx_Count_Last_1H", "Account_Age_Days", "Is_Foreign_IP"]
CAT_COLS = ["City", "Payment_Method", "Merchant_Category", "Device_Type"]
FEATURES = CAT_COLS + NUM_COLS
TARGET = "Is_Fraud"

CITY_MAP = {
    "baghdad": "Baghdad", "بغداد": "Baghdad",
    "erbil": "Erbil", "أربيل": "Erbil",
    "basra": "Basra", "البصرة": "Basra",
    "najaf": "Najaf", "النجف": "Najaf",
    "karbala": "Karbala", "كربلاء": "Karbala",
    "nineveh": "Nineveh", "نينوى": "Nineveh",
    "sulaymaniyah": "Sulaymaniyah", "السليمانية": "Sulaymaniyah",
}
PAY_MAP = {
    "mastercardrafidain": "MasterCard_Rafidain",
    "qicard": "QiCard",
    "zaincash": "ZainCash",
    "fibcard": "FIB_Card",
    "asiahawala": "AsiaHawala",
}

# Plausibility limits (real data tops out at ~4.8M IQD, ~940 km, ~1,800 days;
# anything beyond is a placeholder such as 999999999, 25000 or 99999).
MAX_AMOUNT, MAX_DISTANCE, MAX_ACCOUNT_AGE = 1e8, 5000, 20000


def _norm_pay(x):
    if pd.isna(x):
        return np.nan
    key = "".join(ch for ch in str(x).lower() if ch.isalnum())
    return PAY_MAP.get(key, str(x).strip())


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Standardise text, remove duplicates, turn impossible values into NaN
    (they are imputed later inside the sklearn pipeline, fitted on train only).
    Set drop_duplicates=False for the test file: every row needs a prediction."""
    df = df.copy()
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    df["City"] = df["City"].astype(str).str.strip().str.lower().map(CITY_MAP)
    df["Payment_Method"] = df["Payment_Method"].map(_norm_pay)
    df["Merchant_Category"] = df["Merchant_Category"].astype(str).str.strip()
    df["Device_Type"] = df["Device_Type"].astype("object").where(df["Device_Type"].notna(), np.nan)

    bad = {
        "Amount_IQD": (df["Amount_IQD"] <= 0) | (df["Amount_IQD"] >= MAX_AMOUNT),
        "Distance_From_Home_km": (df["Distance_From_Home_km"] < 0) | (df["Distance_From_Home_km"] > MAX_DISTANCE),
        "Account_Age_Days": (df["Account_Age_Days"] < 0) | (df["Account_Age_Days"] > MAX_ACCOUNT_AGE),
        "Tx_Count_Last_1H": df["Tx_Count_Last_1H"] < 0,
        "Hour_of_Day": ~df["Hour_of_Day"].between(0, 23),
    }
    for col, mask in bad.items():
        df.loc[mask.fillna(False), col] = np.nan
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineered features + missing-value flags (missingness can itself be a signal)."""
    df = df.copy()
    for c in ["Amount_IQD", "Distance_From_Home_km", "Tx_Count_Last_1H", "Account_Age_Days"]:
        df[c + "_missing"] = df[c].isna().astype(int)
    df["Device_Type"] = df["Device_Type"].fillna("Unknown")
    df["Log_Amount"] = np.log1p(df["Amount_IQD"])
    df["Is_Night"] = df["Hour_of_Day"].isin([0, 1, 2, 3, 4, 5]).astype(float)
    df["New_Account"] = (df["Account_Age_Days"] < 180).astype(float)
    df.loc[df["Account_Age_Days"].isna(), "New_Account"] = np.nan
    return df
