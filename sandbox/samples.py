"""Synthetic sample datasets (Finance / Lending / Healthcare) with *intentional* data-quality problems."""
from __future__ import annotations

import numpy as np
import pandas as pd

SAMPLES = {
    "finance": {
        "title": "Finance - Retail Banking Transactions",
        "icon": "🏦",
        "description": "≈1,500 card / account transactions over two years (time series friendly).",
        "issues": [
            "Missing amount / region / balance values",
            "Placeholder text ('N/A', '?', 'unknown')",
            "~45 exact duplicate rows",
            "Amounts stored as text ('$1,234.50') and dates in mixed formats",
            "Extreme amount outliers and negative amounts",
            "Inconsistent categories ('groceries', 'Grocery ', 'DINING', 'Utlities')",
            "Messy column names",
        ],
    },
    "lending": {
        "title": "Lending - Loan Applications",
        "icon": "💳",
        "description": "≈1,400 consumer loan applications with a default flag (good for bivariate analysis).",
        "issues": [
            "Impossible values (age 999 / -1, credit score 0 or 9999)",
            "Income stored as text with $ and commas; income outliers",
            "Missing age / income / credit score / DTI",
            "Inconsistent employment status & loan purpose labels",
            "Boolean flag in mixed representations (Y / Yes / true / N)",
            "~35 duplicate applications",
        ],
    },
    "healthcare": {
        "title": "Healthcare - Hospital Admissions",
        "icon": "🏥",
        "description": "≈1,300 patient admissions with vitals, diagnosis, length of stay and cost.",
        "issues": [
            "Physiologically impossible vitals (BMI 0 / 250, age 150, negative age)",
            "Mixed gender codes (M / Male / male / F / female)",
            "Diagnosis typos ('Diabetis', 'hypertension')",
            "Costs stored as text, missing vitals",
            "Placeholder text for insurance ('None', 'N/A', '-')",
            "Duplicate admission records",
        ],
    },
}


def _inject_missing(rng, s: pd.Series, frac: float) -> pd.Series:
    s = s.copy().astype(object)
    idx = rng.choice(len(s), int(len(s) * frac), replace=False)
    s.iloc[idx] = np.nan
    return s


def _variants(rng, s: pd.Series, table: dict[str, list[str]], frac: float) -> pd.Series:
    s = s.copy()
    for i in np.where(rng.random(len(s)) < frac)[0]:
        v = s.iloc[i]
        if v in table:
            s.iloc[i] = rng.choice(table[v])
    return s


def _money_text(rng, s: pd.Series, frac: float, symbol="$") -> pd.Series:
    s = s.copy().astype(object)
    for i in np.where((rng.random(len(s)) < frac) & s.notna())[0]:
        s.iloc[i] = f"{symbol}{float(s.iloc[i]):,.2f}"
    return s


def _add_duplicates(rng, df: pd.DataFrame, n: int) -> pd.DataFrame:
    dup = df.sample(n, random_state=int(rng.integers(0, 10_000)))
    out = pd.concat([df, dup], ignore_index=True)
    return out.sample(frac=1, random_state=int(rng.integers(0, 10_000))).reset_index(drop=True)


def finance(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 1500
    day = rng.integers(0, 730, n)
    date = pd.Timestamp("2024-01-01") + pd.to_timedelta(day, unit="D")
    cats = ["Groceries", "Dining", "Travel", "Utilities", "Shopping", "Healthcare", "Entertainment", "Salary"]
    cat = rng.choice(cats, n, p=[.22, .17, .06, .12, .17, .06, .1, .10])
    base = {"Groceries": 85, "Dining": 48, "Travel": 420, "Utilities": 110, "Shopping": 130,
            "Healthcare": 150, "Entertainment": 40, "Salary": 3200}
    amt = np.array([rng.lognormal(np.log(base[c]), 0.45) for c in cat])
    amt *= 1 + 0.0004 * day                                     # upward drift
    month = date.month
    amt *= np.where((month == 12) & np.isin(cat, ["Shopping", "Travel", "Dining"]), 1.6, 1.0)  # December peak
    amt *= np.where((month.isin([6, 7])) & (cat == "Travel"), 1.5, 1.0)
    amt = np.round(amt, 2)
    channel = rng.choice(["Online", "POS", "ATM", "Mobile", "Branch"], n, p=[.3, .3, .1, .25, .05])
    hour = np.clip(rng.normal(14, 5, n), 0, 23).astype(int)
    seg = rng.choice(["Retail", "Premium", "SME"], n, p=[.7, .2, .1])
    amt = amt * np.where(seg == "Premium", 1.4, 1.0)
    amt = np.round(amt, 2)
    balance = np.round(rng.normal(5200, 2400, n) + amt * 0.4, 2)
    region = rng.choice(["North", "South", "East", "West", "Central"], n)
    risk = 0.004 + 0.02 * (channel == "Online") + 0.02 * ((hour < 5)) + 0.0001 * np.minimum(amt, 3000)
    fraud = (rng.random(n) < risk).astype(int)

    df = pd.DataFrame({
        "txn_id": [f"T{100000 + i}" for i in range(n)],
        "account_id": rng.integers(1000, 1300, n),
        "txn_date": pd.Series(date).dt.strftime("%Y-%m-%d"),
        "Merchant Category": cat,
        "amount": amt,
        "channel": channel,
        "region": region,
        "customer_segment ": seg,
        "balance_after": balance,
        "txn_hour": hour,
        "is_fraud": fraud,
    })
    # --- inject problems
    ix = rng.choice(n, 8, replace=False)
    df.loc[ix, "amount"] = (df.loc[ix, "amount"] * rng.choice([40, 60, 90], 8)).round(2)       # outliers
    ix = rng.choice(n, 6, replace=False)
    df.loc[ix, "amount"] = -df.loc[ix, "amount"].abs()                                          # negatives
    for i in rng.choice(n, int(n * .08), replace=False):                                        # odd date format
        df.loc[i, "txn_date"] = pd.Timestamp(df.loc[i, "txn_date"]).strftime("%d %b %Y")
    df["Merchant Category"] = _variants(rng, df["Merchant Category"], {
        "Groceries": ["groceries", "Grocery ", "GROCERIES", "Grocerys"],
        "Dining": [" Dining", "DINING", "dining"], "Travel": ["Travel ", "travel", "TRAVEL"],
        "Utilities": ["Utlities", "utilities", "UTILITIES "], "Shopping": ["shopping", "Shoping"],
    }, 0.14)
    df["channel"] = _variants(rng, df["channel"], {"Online": ["online", "ONLINE "], "POS": ["Pos", "pos"],
                                                   "Mobile": ["mobile", "Mobile App"]}, 0.1)
    df["amount"] = _inject_missing(rng, df["amount"], 0.04)
    df["amount"] = _money_text(rng, df["amount"], 0.12)
    df["balance_after"] = _inject_missing(rng, df["balance_after"], 0.05)
    df["region"] = _inject_missing(rng, df["region"], 0.05)
    for i in rng.choice(n, 40, replace=False):
        df.loc[i, "region"] = rng.choice(["N/A", "?", "unknown"])
    df["customer_segment "] = _inject_missing(rng, df["customer_segment "], 0.02)
    df["txn_hour"] = _inject_missing(rng, df["txn_hour"], 0.03)
    return _add_duplicates(rng, df, 45)


def lending(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 1400
    app_date = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")
    age = np.clip(rng.normal(41, 11, n), 21, 72).round().astype(int)
    income = np.round(rng.lognormal(11.05, 0.45, n) * (0.7 + age / 80), -2)
    credit = np.clip(rng.normal(680, 75, n), 400, 850).round().astype(int)
    amount = np.round(income * rng.uniform(0.15, 1.1, n), -2)
    term = rng.choice([12, 24, 36, 48, 60], n, p=[.1, .2, .35, .15, .2])
    rate = np.round(np.clip(22 - (credit - 400) / 450 * 14 + rng.normal(0, 1.2, n), 4.5, 28), 2)
    dti = np.round(np.clip(rng.normal(0.30, 0.1, n) + amount / (income * 6), 0.02, 0.75), 3)
    delinq = rng.poisson(np.clip((720 - credit) / 120, 0.05, 3))
    z = -2.2 + (680 - credit) / 70 + 3.5 * (dti - .3) + 0.12 * (rate - 12) + 0.2 * delinq
    default = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    emp = rng.choice(["Employed", "Self-Employed", "Unemployed", "Retired"], n, p=[.66, .18, .06, .10])
    purpose = rng.choice(["Debt Consolidation", "Home Improvement", "Auto", "Education", "Medical", "Business"], n,
                         p=[.32, .18, .2, .1, .08, .12])
    home = rng.choice(["Rent", "Own", "Mortgage"], n, p=[.4, .15, .45])
    cosign = rng.choice(["Yes", "No"], n, p=[.15, .85])

    df = pd.DataFrame({
        "loan_id": [f"L{50000 + i}" for i in range(n)],
        "application_date": pd.Series(app_date).dt.strftime("%Y-%m-%d"),
        "age": age, "annual_income": income, "loan_amount": amount, "term_months": term,
        "interest_rate": rate, "credit_score": credit, "dti_ratio": dti,
        "num_delinquencies": delinq,
        "employment_status": emp, "loan_purpose": purpose, "home_ownership": home,
        "has_cosigner": cosign, "default": default,
    })
    # --- inject problems
    df["age"] = df["age"].astype(object)
    for i, v in zip(rng.choice(n, 5, replace=False), [999] * 5):
        df.loc[i, "age"] = v
    for i in rng.choice(n, 3, replace=False):
        df.loc[i, "age"] = -1
    df.loc[rng.choice(n, 4, replace=False), "credit_score"] = 9999
    df.loc[rng.choice(n, 3, replace=False), "credit_score"] = 0
    ix = rng.choice(n, 6, replace=False)
    df.loc[ix, "annual_income"] = df.loc[ix, "annual_income"] * 25
    df["age"] = _inject_missing(rng, df["age"], 0.05)
    df["annual_income"] = _inject_missing(rng, df["annual_income"], 0.07)
    df["annual_income"] = _money_text(rng, df["annual_income"], 0.2)
    df["credit_score"] = _inject_missing(rng, df["credit_score"], 0.04)
    df["dti_ratio"] = _inject_missing(rng, df["dti_ratio"], 0.06)
    df["employment_status"] = _variants(rng, df["employment_status"], {
        "Employed": ["employed", "EMPLOYED", "Employed "], "Self-Employed": ["Self Employed", "self-employed", "self_employed"],
        "Unemployed": ["unemployed", "Un-employed"], "Retired": ["retired", "RETIRED"]}, 0.2)
    for i in rng.choice(n, 30, replace=False):
        df.loc[i, "employment_status"] = rng.choice(["unknown", "N/A", "-"])
    df["loan_purpose"] = _variants(rng, df["loan_purpose"], {
        "Debt Consolidation": ["debt consolidation", "Debt Consolidaton", "DEBT CONSOLIDATION"],
        "Home Improvement": ["home improvement", "Home improvement"], "Auto": ["auto", "Auto Loan"],
        "Medical": ["medical", "Medcal"]}, 0.15)
    df["home_ownership"] = _variants(rng, df["home_ownership"], {"Rent": ["RENT", "rent"], "Mortgage": ["mortgage", "MORTGAGE "]}, 0.1)
    df["has_cosigner"] = _variants(rng, df["has_cosigner"], {"Yes": ["Y", "true", "yes"], "No": ["N", "false", "no"]}, 0.45)
    return _add_duplicates(rng, df, 35)


def healthcare(seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 1300
    adm = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    age = np.clip(rng.normal(55, 18, n), 1, 95).round().astype(int)
    gender = rng.choice(["Male", "Female"], n, p=[.49, .51])
    bmi = np.round(np.clip(rng.normal(27.5, 5.2, n), 14, 50), 1)
    sbp = np.round(np.clip(rng.normal(118, 14, n) + (age - 50) * 0.5 + (bmi - 27) * 0.7, 80, 210))
    dbp = np.round(np.clip(sbp * 0.6 + rng.normal(0, 6, n), 50, 120))
    chol = np.round(np.clip(rng.normal(190, 38, n) + (bmi - 27) * 1.8, 100, 380))
    gluc = np.round(np.clip(rng.lognormal(4.62, 0.22, n) + (bmi - 27) * 0.8, 60, 320))
    smoker = rng.choice(["Yes", "No"], n, p=[.22, .78])
    diag = rng.choice(["Hypertension", "Diabetes", "Cardiac", "Respiratory", "Orthopedic", "Oncology"], n,
                      p=[.22, .2, .14, .16, .18, .10])
    dmult = pd.Series(diag).map({"Hypertension": 3.2, "Diabetes": 4.0, "Cardiac": 6.5, "Respiratory": 5.0,
                                 "Orthopedic": 3.8, "Oncology": 8.5}).values
    los = np.clip(np.round(rng.gamma(2.2, dmult / 2.2) + (age - 50) * 0.04), 1, 45).astype(int)
    cost = np.round(los * rng.normal(1700, 260, n) * pd.Series(diag).map({"Cardiac": 1.5, "Oncology": 1.9}).fillna(1).values, 2)
    readm = (rng.random(n) < (0.06 + 0.004 * los + 0.002 * np.maximum(age - 60, 0))).astype(int)
    ins = rng.choice(["Private", "Medicare", "Medicaid", "Self-Pay"], n, p=[.45, .3, .15, .1])
    unit = rng.choice(["ICU", "General Ward", "Cardiology", "Oncology", "Orthopedics"], n, p=[.1, .45, .2, .1, .15])

    df = pd.DataFrame({
        "patient_id": [f"P{20000 + i}" for i in range(n)],
        "admission_date": pd.Series(adm).dt.strftime("%Y-%m-%d"),
        "age": age, "gender": gender, "bmi": bmi, "systolic_bp": sbp, "diastolic_bp": dbp,
        "cholesterol": chol, "glucose": gluc, "smoker": smoker, "diagnosis": diag,
        "length_of_stay": los, "total_cost": cost, "insurance_type": ins, "hospital_unit": unit,
        "readmitted_30d": readm,
    })
    # --- inject problems
    df["age"] = df["age"].astype(object)
    df.loc[rng.choice(n, 4, replace=False), "age"] = 150
    df.loc[rng.choice(n, 3, replace=False), "age"] = -3
    df.loc[rng.choice(n, 5, replace=False), "bmi"] = 0
    df.loc[rng.choice(n, 4, replace=False), "bmi"] = 250
    df.loc[rng.choice(n, 4, replace=False), "systolic_bp"] = 0
    df["gender"] = _variants(rng, df["gender"], {"Male": ["M", "male", "MALE", "m"], "Female": ["F", "female", "f", "FEMALE"]}, 0.4)
    for i in rng.choice(n, 10, replace=False):
        df.loc[i, "gender"] = "Other"
    df["diagnosis"] = _variants(rng, df["diagnosis"], {
        "Diabetes": ["Diabetis", "diabetes"], "Hypertension": ["hypertension", "Hypertention"],
        "Cardiac": ["cardiac", "Cardiac "], "Respiratory": ["respiratory"]}, 0.15)
    df["smoker"] = _variants(rng, df["smoker"], {"Yes": ["Y", "true", "yes"], "No": ["N", "false", "no"]}, 0.4)
    df["age"] = _inject_missing(rng, df["age"], 0.03)
    for col, f in [("bmi", .06), ("cholesterol", .09), ("glucose", .07), ("systolic_bp", .03), ("diastolic_bp", .03)]:
        df[col] = _inject_missing(rng, df[col], f)
    df["total_cost"] = _money_text(rng, df["total_cost"], 0.3)
    df["total_cost"] = _inject_missing(rng, df["total_cost"], 0.03)
    df["insurance_type"] = _inject_missing(rng, df["insurance_type"], 0.02)
    for i in rng.choice(n, 45, replace=False):
        df.loc[i, "insurance_type"] = rng.choice(["None", "N/A", "-"])
    return _add_duplicates(rng, df, 30)


GENERATORS = {"finance": finance, "lending": lending, "healthcare": healthcare}


def sample_csv(name: str) -> bytes:
    if name not in GENERATORS:
        raise ValueError(f"Unknown sample '{name}'.")
    return GENERATORS[name]().to_csv(index=False).encode("utf-8")
