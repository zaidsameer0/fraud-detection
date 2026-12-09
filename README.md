# 🛡️ Smart Fraud Detection in Electronic Payments (Iraq) — Track 2

Data & AI Hackathon · Ministry of Youth and Sports × University of Baghdad, College of AI

**Team:** _Bizarre_ · **Members:** _Zaid Sameer Hasson, Husseion Yassir Kadhum, Haider Hamed Alwan_ · **Live demo:** _https://fraud-detection-3wkipfaj84tqeez7njwxmh.streamlit.app/_

## Goal
Detect fraudulent payment transactions (`Is_Fraud = 1`) among mostly normal ones (~15 % fraud) while keeping false alarms low.

## Repository contents
| File | Purpose |
|---|---|
| `fraud_detection_track2.ipynb` | Full pipeline: audit → cleaning → EDA → models → validation → submission |
| `fraud_utils.py` | Cleaning + feature code shared by the notebook and the app |
| `submission_track2.csv` | Final predictions for the test file (`Transaction_ID`, `Is_Fraud`) |
| `app.py` | Streamlit demo (bonus) |
| `fraud_model.joblib` | Trained model used by the demo |
| `data/` | Provided train and test CSVs |

## Data cleaning
The real files use slightly different column names from the PDF brief (`Payment_Method`, `Amount_IQD`, `Is_Fraud`, …); the code follows the real files.

| Problem found in train | Fix |
|---|---|
| 15 exact duplicate rows | Dropped (train only; test rows are never dropped) |
| 27 spellings of 7 cities (Arabic, upper/lower case, trailing spaces) | Mapped to 7 canonical names |
| 18 spellings of 5 payment methods (`qicard`, `Qi_Card`, `Zain Cash`, …) | Mapped to 5 canonical names |
| Placeholder values: amount `999999999`, distance `25000`, account age `99999` | Set to `NaN` (real data tops out at ~4.8M IQD, ~940 km, ~1,800 days) |
| Impossible values: negative/zero amount, negative distance, negative account age | Set to `NaN` |
| ~27 missing values per numeric column, 28 in `Device_Type` | Median imputation inside the pipeline (fit on training folds only); `Device_Type` → `Unknown`; "was missing" flags added |

## Preprocessing & imbalance
One-hot encoding for categories, `StandardScaler` for numbers, plus engineered features (`Log_Amount`, `Is_Night`, `New_Account`). Imbalance handled with `class_weight='balanced'` and, as an alternative, `SMOTE` (applied inside cross-validation folds only, so no leakage).

## Results (fraud class)
5×3 repeated stratified cross-validation on the cleaned training data:

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Logistic Regression (balanced)** ✅ | 1.000 | 1.000 | 1.000 |
| Logistic Regression + SMOTE | 1.000 | 1.000 | 1.000 |
| Random Forest (balanced) | 1.000 | 0.996 | 0.998 |
| Random Forest + SMOTE | 1.000 | 0.996 | 0.998 |
| Gradient Boosting | 0.997 | 0.963 | 0.979 |

On a stratified 20 % hold-out (120 rows, split before fitting) the selected model reached accuracy, precision, recall and F1 of **1.00** (confusion matrix: 102 TN, 0 FP, 0 FN, 18 TP).

**Selected model:** Logistic Regression with balanced class weights. All top models tie, so we chose the simplest and most explainable one. Strongest signals: distance from home, burst of transactions in the last hour, new accounts, large amounts, night-time, foreign IP.

**Honest note on the scores:** they are perfect because this dataset is very easy to separate (a depth-2 decision tree on distance and amount already separates the classes). We checked for leakage: `Transaction_ID` is excluded and the missing-value flags carry no signal. Expect lower numbers on real bank data.

## Test predictions
`submission_track2.csv` has 120 rows (same IDs and order as the test file): 17 flagged as fraud (14.2 %), in line with the ~15 % training rate.

## Run it
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace fraud_detection_track2.ipynb   # re-creates submission + model
streamlit run app.py
```

## Demo app
Check a single transaction with a form, or upload a CSV (messy spellings and bad values are cleaned automatically) and download predictions.
