import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_handler import encode_categoricals, preprocess


CLASSIFIERS = {
    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1500,
        random_state=42,
        class_weight="balanced",
    ),
    "SVM": SVC(
        kernel="rbf",
        random_state=42,
        probability=True,
        class_weight="balanced",
    ),
}

REGRESSORS = {
    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        random_state=42,
        n_jobs=-1,
    ),
    "Linear Regression": LinearRegression(),
}

NON_FEATURE_COLUMNS = {
    "ID", "Name", "Photo", "Flag", "Club Logo", "Kit Number",
    "Value", "Wage", "Release Clause", "Height", "Weight", "Position",
    "Joined", "Loaned From", "Contract Valid Until", "Best Overall Rating",
}

HIGH_CARDINALITY_LIMIT = 80

DERIVED_TARGET_SOURCES = {
    "Rating_Level": ["Overall"],
    "Potential_Level": ["Potential"],
    "Market_Value_Level": ["Value_EUR", "Value_Million", "Value_per_Overall"],
}

REGRESSION_LEAKAGE = {
    "Value_EUR": ["Value_Million", "Value_per_Overall", "Market_Value_Level"],
    "Value_Million": ["Value_EUR", "Value_per_Overall", "Market_Value_Level"],
    "Wage_EUR": ["Wage_Thousand", "Wage_per_Overall"],
    "Wage_Thousand": ["Wage_EUR", "Wage_per_Overall"],
    "Release_Clause_EUR": ["Release_Clause_Million"],
    "Release_Clause_Million": ["Release_Clause_EUR"],
    "Overall": ["Rating_Level"],
    "Potential": ["Potential_Level"],
}


def _drop_unusable_feature_columns(df: pd.DataFrame, target_col: str, task: str) -> pd.DataFrame:
    X = df.drop(columns=[target_col], errors="ignore").copy()

    drop_cols = [c for c in NON_FEATURE_COLUMNS if c in X.columns]

    # Hindari leakage dari target turunan
    if task == "classification":
        drop_cols += [c for c in DERIVED_TARGET_SOURCES.get(target_col, []) if c in X.columns]
    elif task == "regression":
        drop_cols += [c for c in REGRESSION_LEAKAGE.get(target_col, []) if c in X.columns]

    # Drop object dengan kategori terlalu banyak, seperti Club/Name jika lolos
    for col in X.select_dtypes(include=["object", "category", "bool"]).columns:
        if X[col].nunique(dropna=True) > HIGH_CARDINALITY_LIMIT:
            drop_cols.append(col)

    X = X.drop(columns=list(set(drop_cols)), errors="ignore")
    return X


def _prepare_supervised_data(df: pd.DataFrame, target_col: str, task: str):
    df_clean = preprocess(df)

    if target_col not in df_clean.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan.")

    data = df_clean.dropna(subset=[target_col]).copy()
    y = data[target_col]
    X = _drop_unusable_feature_columns(data, target_col, task=task)

    # Encode kategori setelah kolom yang tidak berguna dibuang
    X = preprocess(X)
    X = encode_categoricals(X)
    X = X.select_dtypes(include=[np.number])

    # Drop kolom konstan karena tidak membantu model
    constant_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    X = X.drop(columns=constant_cols, errors="ignore")

    if X.empty:
        raise ValueError("Tidak ada fitur numerik/kategorik yang valid untuk model.")

    return X, y


def _safe_train_test_split(X, y, test_size):
    n_samples = len(y)
    n_classes = y.nunique()
    class_counts = y.value_counts()

    if n_classes < 2:
        raise ValueError("Target klasifikasi harus memiliki minimal 2 kelas.")

    if class_counts.min() < 2:
        rare = class_counts[class_counts < 2].index.tolist()
        raise ValueError(
            "Target masih memiliki kelas yang jumlah datanya kurang dari 2. "
            f"Kelas bermasalah: {rare[:5]}"
        )

    test_n = int(np.ceil(n_samples * test_size))
    train_n = n_samples - test_n
    can_stratify = test_n >= n_classes and train_n >= n_classes

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y if can_stratify else None,
    )


# =========================================================
# CLASSIFICATION
# =========================================================

def run_classification(
    df: pd.DataFrame,
    target_col: str,
    model_name: str = "Random Forest",
    test_size: float = 0.2,
) -> dict:
    X, y = _prepare_supervised_data(df, target_col, task="classification")
    y = y.astype(str)

    X_train, X_test, y_train, y_test = _safe_train_test_split(X, y, test_size)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = CLASSIFIERS.get(model_name, CLASSIFIERS["Random Forest"])
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        feature_importance = dict(zip(X.columns, model.feature_importances_.round(4)))
    elif hasattr(model, "coef_"):
        coef = np.abs(model.coef_)
        if coef.ndim == 2:
            coef = coef.mean(axis=0)
        feature_importance = dict(zip(X.columns, coef.round(4)))

    return {
        "model_name": model_name,
        "accuracy": round(float(accuracy), 4),
        "report": report,
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
        "classes": labels,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "features_used": X.columns.tolist(),
    }


# =========================================================
# REGRESSION
# =========================================================

def run_regression(
    df: pd.DataFrame,
    target_col: str,
    model_name: str = "Random Forest",
    test_size: float = 0.2,
) -> dict:
    X, y = _prepare_supervised_data(df, target_col, task="regression")
    y = pd.to_numeric(y, errors="coerce")

    valid_idx = y.dropna().index
    X = X.loc[valid_idx]
    y = y.loc[valid_idx]

    if y.nunique() < 5:
        raise ValueError("Target regresi harus berupa angka dengan variasi nilai yang cukup banyak.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = REGRESSORS.get(model_name, REGRESSORS["Random Forest"])
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    feature_importance = {}
    if hasattr(model, "feature_importances_"):
        feature_importance = dict(zip(X.columns, model.feature_importances_.round(4)))
    elif hasattr(model, "coef_"):
        feature_importance = dict(zip(X.columns, np.abs(model.coef_).round(4)))

    return {
        "model_name": model_name,
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "r2": round(float(r2), 4),
        "y_actual": y_test.values.tolist(),
        "y_predicted": np.round(y_pred, 4).tolist(),
        "feature_importance": feature_importance,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "features_used": X.columns.tolist(),
    }


# =========================================================
# CLUSTERING
# =========================================================

def find_optimal_k(X_scaled: np.ndarray, max_k: int = 10) -> dict:
    """Elbow method yang dibuat cepat dengan sampling untuk data besar."""
    n_samples = X_scaled.shape[0]
    max_k = min(max_k, n_samples - 1)

    if max_k < 2:
        raise ValueError("Data terlalu sedikit untuk mencari K optimal.")

    # Elbow dan silhouette cukup pakai sample agar dashboard tidak berat.
    if n_samples > 1000:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(n_samples, size=1000, replace=False)
        X_eval = X_scaled[sample_idx]
    else:
        X_eval = X_scaled

    k_values = list(range(2, max_k + 1))
    inertias, silhouettes = [], []

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=1, max_iter=50, algorithm="lloyd")
        labels = km.fit_predict(X_eval)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(X_eval, labels, sample_size=min(800, len(X_eval)), random_state=42)))

    return {
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": [round(s, 4) for s in silhouettes],
        "best_k": k_values[int(np.argmax(silhouettes))],
    }


def run_clustering(
    df: pd.DataFrame,
    n_clusters: int = 3,
    feature_cols: list | None = None,
) -> dict:
    df_clean = preprocess(df)

    if feature_cols:
        valid_cols = [c for c in feature_cols if c in df_clean.columns]
        X = df_clean[valid_cols].copy()
    else:
        X = df_clean.select_dtypes(include=[np.number]).copy()

    X = X.select_dtypes(include=[np.number])
    X = X.dropna(axis=1, how="all")
    X = X.fillna(X.median(numeric_only=True))

    constant_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    X = X.drop(columns=constant_cols, errors="ignore")

    if X.shape[1] < 2:
        raise ValueError("Minimal diperlukan 2 fitur numerik untuk clustering.")

    if len(X) <= n_clusters:
        raise ValueError("Jumlah data harus lebih banyak daripada jumlah cluster.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    elbow = find_optimal_k(X_scaled, max_k=min(10, len(X) - 1))

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=1, max_iter=50, algorithm="lloyd")
    labels = km.fit_predict(X_scaled)
    sil_score = silhouette_score(X_scaled, labels, sample_size=min(2000, len(X_scaled)), random_state=42)

    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(X_scaled)

    df_result = X.copy()
    df_result["Cluster"] = labels
    cluster_stats = df_result.groupby("Cluster").mean(numeric_only=True).round(2)

    return {
        "labels": labels.tolist(),
        "n_clusters": n_clusters,
        "silhouette_score": round(float(sil_score), 4),
        "pca_x": coords_2d[:, 0].round(4).tolist(),
        "pca_y": coords_2d[:, 1].round(4).tolist(),
        "cluster_stats": cluster_stats,
        "elbow": elbow,
        "features_used": X.columns.tolist(),
        "pca_variance": pca.explained_variance_ratio_.round(4).tolist(),
    }
