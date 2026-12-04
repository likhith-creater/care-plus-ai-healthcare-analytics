import io
import os
import secrets
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

load_dotenv()

API_KEY = os.getenv("APP_API_KEY", "myhealthproject123")

app = FastAPI(title="Healthcare Backend API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def verify_key(x_api_key: str):
    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")

def clean_data(df):
    df = df.copy()
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    df[categorical_cols] = df[categorical_cols].fillna("Unknown")
    df = df.drop_duplicates()
    return df

def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ])

def risk_label(prob):
    if prob < 0.35:
        return "Low"
    elif prob < 0.70:
        return "Medium"
    return "High"

@app.get("/")
def home():
    return {"message": "FastAPI backend is running"}

@app.post("/module1/readmission")
async def module1_readmission(
    file: UploadFile = File(...),
    target_col: str = Form(...),
    x_api_key: str = Header(...)
):
    verify_key(x_api_key)

    content = await file.read()
    df = pd.read_csv(io.BytesIO(content))
    df = clean_data(df)

    if target_col not in df.columns:
        raise HTTPException(status_code=400, detail="Target column not found")

    df = df.dropna(subset=[target_col])
    X = df.drop(columns=[target_col])
    y_raw = df[target_col].astype(str)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    preprocessor = build_preprocessor(X)

    counts = pd.Series(y).value_counts()
    stratify_y = y if counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify_y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X)
    if len(le.classes_) == 2:
        prob = pipeline.predict_proba(X)[:, 1]
    else:
        prob = np.max(pipeline.predict_proba(X), axis=1)

    report = df.copy()
    report["predicted_readmission"] = pred.tolist()
    report["readmission_probability"] = np.round(prob, 4)
    report["risk_label"] = [risk_label(p) for p in prob]

    return {
        "rows": int(report.shape[0]),
        "columns": int(report.shape[1]),
        "data": report.to_dict(orient="records")
    }