"""Preprocessing otomatis dataset Telco Customer Churn.

Tahapannya sama dengan notebook Eksperimen_Rifqi-Alan-Maulana.ipynb:
1. menangani missing value, 2. menghapus duplikat, 3. memeriksa outlier (IQR),
4. binning tenure, 5. encoding, 6. split data, 7. standarisasi.

Contoh:
    python preprocessing/automate_Rifqi-Alan-Maulana.py
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR.parent / "telco_churn_raw" / "telco_churn.csv"
OUTPUT_DIR = BASE_DIR / "telco_churn_preprocessing"

TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen"]
TENURE_BINS = [-1, 12, 24, 48, 60, float("inf")]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-60", "61+"]


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def clean_data(df):
    """Menangani missing value dan duplikat, lalu membuang kolom ID."""
    df = df.copy()
    # TotalCharges terbaca sebagai teks karena berisi spasi kosong.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # Nilai kosong hanya muncul pada tenure = 0: pelanggan belum pernah ditagih.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    df = df.drop_duplicates(subset="customerID")
    return df.drop(columns="customerID")


def cap_outliers(df, columns=NUMERIC):
    """Membatasi nilai di luar 1.5 x IQR. Data awal tidak punya outlier,
    langkah ini menjaga pipeline saat data baru masuk."""
    df = df.copy()
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return df


def add_tenure_group(df):
    df = df.copy()
    df["tenure_group"] = pd.cut(
        df["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS
    ).astype(str)
    return df


def build_preprocessor(X):
    categorical = [c for c in X.columns if c not in NUMERIC + BINARY]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("bin", "passthrough", BINARY),
            (
                "cat",
                OneHotEncoder(
                    drop="if_binary", handle_unknown="ignore", sparse_output=False
                ),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )


def preprocess(raw_path=RAW_PATH, output_dir=OUTPUT_DIR, test_size=0.2, seed=42):
    """Mengembalikan (train, test) siap latih dan menyimpannya ke output_dir."""
    df = add_tenure_group(cap_outliers(clean_data(load_data(raw_path))))
    X = df.drop(columns=TARGET)
    y = df[TARGET].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    # fit hanya pada data latih supaya tidak ada kebocoran data.
    preprocessor = build_preprocessor(X_train)
    columns = preprocessor.fit(X_train).get_feature_names_out()
    train = pd.DataFrame(preprocessor.transform(X_train), columns=columns).astype(float)
    test = pd.DataFrame(preprocessor.transform(X_test), columns=columns).astype(float)
    train[TARGET] = y_train.to_numpy()
    test[TARGET] = y_test.to_numpy()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    return train, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=RAW_PATH)
    parser.add_argument("--output", default=OUTPUT_DIR)
    args = parser.parse_args()
    train, test = preprocess(args.input, args.output)
    print(f"train: {train.shape}, test: {test.shape}, disimpan di {args.output}")
