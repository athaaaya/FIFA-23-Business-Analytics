import re
import numpy as np
import pandas as pd


# =========================================================
# FILE LOADER
# =========================================================

def load_file(uploaded_file) -> pd.DataFrame:
    """Load CSV / Excel, lalu bersihkan otomatis jika formatnya dataset FIFA."""
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    elif name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file, engine="openpyxl")
    elif name.endswith(".xls"):
        df = pd.read_excel(uploaded_file, engine="xlrd")
    else:
        raise ValueError("Format file tidak didukung. Gunakan .csv, .xlsx, atau .xls")

    df = clean_fifa_data(df)
    return df


# =========================================================
# FIFA-SPECIFIC CLEANING
# =========================================================

def money_to_number(value):
    """Convert FIFA money format: €91M, €750K, €500 -> angka EUR."""
    if pd.isna(value):
        return np.nan

    text = str(value).strip().replace("€", "").replace(",", "")
    if text in ["", "nan", "None"]:
        return np.nan

    multiplier = 1
    if text.endswith("M"):
        multiplier = 1_000_000
        text = text[:-1]
    elif text.endswith("K"):
        multiplier = 1_000
        text = text[:-1]

    try:
        return float(text) * multiplier
    except ValueError:
        return np.nan


def extract_number(value):
    """Ambil angka dari string seperti 189cm, 82kg, atau HTML sederhana."""
    if pd.isna(value):
        return np.nan
    found = re.findall(r"\d+(?:\.\d+)?", str(value))
    return float(found[0]) if found else np.nan


def clean_html_text(value):
    """Hapus tag HTML dan ambil teks terakhir, misalnya '<span>SUB' -> 'SUB'."""
    if pd.isna(value):
        return "Unknown"
    text = re.sub(r"<.*?>", "", str(value))
    text = text.replace("&nbsp;", " ").strip()
    return text if text else "Unknown"


def clean_fifa_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Membersihkan dataset FIFA 23 tanpa menghapus kolom asli.
    Kolom baru dibuat agar aman untuk EDA, klasifikasi, regresi, dan clustering.
    """
    df = df.copy()

    # Bersihkan uang
    if "Value" in df.columns:
        df["Value_EUR"] = df["Value"].apply(money_to_number)
        df["Value_Million"] = (df["Value_EUR"] / 1_000_000).round(3)

    if "Wage" in df.columns:
        df["Wage_EUR"] = df["Wage"].apply(money_to_number)
        df["Wage_Thousand"] = (df["Wage_EUR"] / 1_000).round(3)

    if "Release Clause" in df.columns:
        df["Release_Clause_EUR"] = df["Release Clause"].apply(money_to_number)
        df["Release_Clause_Million"] = (df["Release_Clause_EUR"] / 1_000_000).round(3)

    # Bersihkan tinggi / berat
    if "Height" in df.columns:
        df["Height_cm"] = df["Height"].apply(extract_number)

    if "Weight" in df.columns:
        df["Weight_kg"] = df["Weight"].apply(extract_number)

    # Bersihkan position dari HTML
    if "Position" in df.columns:
        df["Position_Clean"] = df["Position"].apply(clean_html_text)

    # Best Overall Rating kadang object / teks
    if "Best Overall Rating" in df.columns:
        df["Best_Overall_Rating_Num"] = df["Best Overall Rating"].apply(extract_number)

    # Feature bisnis tambahan
    if {"Potential", "Overall"}.issubset(df.columns):
        df["Growth_Potential"] = df["Potential"] - df["Overall"]

    if {"Value_EUR", "Overall"}.issubset(df.columns):
        df["Value_per_Overall"] = np.where(
            df["Overall"] > 0,
            (df["Value_EUR"] / df["Overall"]).round(2),
            np.nan,
        )

    if {"Wage_EUR", "Overall"}.issubset(df.columns):
        df["Wage_per_Overall"] = np.where(
            df["Overall"] > 0,
            (df["Wage_EUR"] / df["Overall"]).round(2),
            np.nan,
        )

    # Target klasifikasi yang aman
    if "Overall" in df.columns:
        df["Rating_Level"] = pd.cut(
            df["Overall"],
            bins=[0, 60, 70, 80, 100],
            labels=["Low", "Medium", "High", "Elite"],
            include_lowest=True,
        ).astype("object")

    if "Potential" in df.columns:
        df["Potential_Level"] = pd.cut(
            df["Potential"],
            bins=[0, 65, 75, 85, 100],
            labels=["Low", "Medium", "High", "Elite"],
            include_lowest=True,
        ).astype("object")

    if "Value_EUR" in df.columns:
        # qcut dibuat duplicate-safe agar tidak error jika ada nilai yang sama banyak
        try:
            df["Market_Value_Level"] = pd.qcut(
                df["Value_EUR"].rank(method="first"),
                q=4,
                labels=["Low", "Medium", "High", "Premium"],
            ).astype("object")
        except Exception:
            df["Market_Value_Level"] = "Unknown"

    return df


# =========================================================
# SUMMARY + PREPROCESSING
# =========================================================

def get_data_summary(df: pd.DataFrame) -> dict:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    missing = df.isnull().sum()
    missing_pct = (missing / max(len(df), 1) * 100).round(2)

    return {
        "total_rows": len(df),
        "total_cols": len(df.columns),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "missing_values": missing[missing > 0].to_dict(),
        "missing_pct": missing_pct[missing > 0].to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1_048_576, 2),
    }


def preprocess(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """
    Preprocessing aman:
    - Drop kolom dengan missing >80%
    - Isi missing numerik dengan median/mean/0
    - Isi missing kategorik dengan modus/Unknown
    """
    df = df.copy()
    df = df.loc[:, df.isnull().mean() < 0.80]

    for col in df.columns:
        if df[col].isnull().sum() == 0:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            if strategy == "mean":
                fill_value = df[col].mean()
            elif strategy == "zero":
                fill_value = 0
            else:
                fill_value = df[col].median()

            if pd.isna(fill_value):
                fill_value = 0
            df[col] = df[col].fillna(fill_value)
        else:
            mode_val = df[col].mode(dropna=True)
            fill_value = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_value)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode kategorik dengan factorize agar model ML bisa membaca fitur teks."""
    df = df.copy()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns

    for col in cat_cols:
        df[col] = pd.factorize(df[col].astype(str), sort=True)[0]

    return df


# =========================================================
# DROPDOWN HELPERS: agar target ML aman
# =========================================================

ID_OR_RAW_COLUMNS = {
    "ID", "Name", "Photo", "Flag", "Club Logo", "Kit Number",
    "Value", "Wage", "Release Clause", "Height", "Weight", "Position",
    "Joined", "Loaned From", "Contract Valid Until", "Best Overall Rating",
}

REGRESSION_BLACKLIST = {
    "ID", "Kit Number",
}


def get_classification_targets(
    df: pd.DataFrame,
    min_class_count: int = 2,
    max_classes: int = 25,
) -> list:
    """
    Hanya munculkan target klasifikasi yang aman:
    - kategorik / diskrit
    - minimal punya 2 kelas
    - tidak terlalu banyak kelas
    - setiap kelas minimal punya 2 data
    """
    candidates = []

    for col in df.columns:
        if col in ID_OR_RAW_COLUMNS:
            continue

        series = df[col].dropna()
        if series.empty:
            continue

        unique_count = series.nunique()
        is_categorical = (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_categorical_dtype(series)
            or pd.api.types.is_bool_dtype(series)
        )
        is_discrete_numeric = pd.api.types.is_numeric_dtype(series) and unique_count <= 12

        if not (is_categorical or is_discrete_numeric):
            continue

        if unique_count < 2 or unique_count > max_classes:
            continue

        counts = series.astype(str).value_counts()
        if counts.min() < min_class_count:
            continue

        candidates.append(col)

    preferred_order = [
        "Rating_Level", "Potential_Level", "Market_Value_Level",
        "Preferred Foot", "Position_Clean", "Work Rate", "Body Type", "Real Face",
    ]
    ordered = [c for c in preferred_order if c in candidates]
    ordered += [c for c in candidates if c not in ordered]
    return ordered


def get_regression_targets(df: pd.DataFrame, min_unique: int = 10) -> list:
    """
    Hanya munculkan target regresi yang masuk akal:
    - numerik
    - bukan ID / nomor jersey
    - variasi nilai cukup banyak
    """
    candidates = []

    for col in df.select_dtypes(include=[np.number]).columns:
        if col in REGRESSION_BLACKLIST:
            continue

        series = df[col].dropna()
        if series.nunique() >= min_unique:
            candidates.append(col)

    preferred_order = [
        "Value_EUR", "Overall", "Potential", "Wage_EUR", "Release_Clause_EUR",
        "Age", "Special", "Growth_Potential", "Height_cm", "Weight_kg",
    ]
    ordered = [c for c in preferred_order if c in candidates]
    ordered += [c for c in candidates if c not in ordered]
    return ordered


def get_clustering_features(df: pd.DataFrame) -> list:
    """Fitur numerik yang aman untuk clustering."""
    exclude = {"ID", "Kit Number"}
    preferred = [
        "Age", "Overall", "Potential", "Growth_Potential", "Special",
        "Value_Million", "Wage_Thousand", "Release_Clause_Million",
        "International Reputation", "Weak Foot", "Skill Moves",
        "Height_cm", "Weight_kg",
    ]
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
    ordered = [c for c in preferred if c in numeric_cols]
    ordered += [c for c in numeric_cols if c not in ordered]
    return ordered


# =========================================================
# DEMO DATA
# =========================================================

def generate_dummy_data(n: int = 1000) -> pd.DataFrame:
    np.random.seed(42)
    df = pd.DataFrame({
        "ID": range(1, n + 1),
        "Name": [f"Player {i}" for i in range(1, n + 1)],
        "Age": np.random.randint(17, 40, n),
        "Nationality": np.random.choice(["England", "Spain", "Brazil", "France", "Germany"], n),
        "Overall": np.random.randint(50, 91, n),
        "Potential": np.random.randint(55, 95, n),
        "Club": np.random.choice(["Club A", "Club B", "Club C", "Club D"], n),
        "Value": np.random.choice(["€500K", "€1.2M", "€5M", "€12M", "€40M"], n),
        "Wage": np.random.choice(["€2K", "€10K", "€35K", "€80K"], n),
        "Preferred Foot": np.random.choice(["Right", "Left"], n, p=[0.75, 0.25]),
        "Position": np.random.choice(["ST", "CM", "CB", "GK", "LW", "RB"], n),
        "Height": np.random.randint(165, 200, n).astype(str) + "cm",
        "Weight": np.random.randint(60, 95, n).astype(str) + "kg",
        "Skill Moves": np.random.randint(1, 6, n),
        "Weak Foot": np.random.randint(1, 6, n),
        "International Reputation": np.random.randint(1, 6, n),
        "Special": np.random.randint(1200, 2300, n),
    })
    df["Potential"] = np.maximum(df["Potential"], df["Overall"])
    return clean_fifa_data(df)
