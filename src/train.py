import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.linear_model import LogisticRegression, LinearRegression



def infer_problem_type(y: pd.Series) -> str:
    # Heurística simples:
    # - poucos valores únicos => classificação
    # - muitos valores únicos numéricos => regressão
    unique = y.dropna().unique()
    if y.dtype == "object":
        return "classification"
    if len(unique) <= 20:
        return "classification"
    return "regression"


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop"
    )


def train_baseline(df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42):
    df = df.dropna(subset=[target_col]).copy()

    X = df.drop(columns=[target_col])
    y = df[target_col]

    problem_type = infer_problem_type(y)

    pre = build_preprocessor(X)

    if problem_type == "classification":
        model = LogisticRegression(max_iter=1000)
    else:
        model = LinearRegression()

    pipe = Pipeline(steps=[
        ("preprocess", pre),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    metrics = {"problem_type": problem_type, "target_col": target_col, "test_size": test_size}

    if problem_type == "classification":
        # se for classificação, preds podem vir como classes diretamente
        metrics["accuracy"] = float(accuracy_score(y_test, preds))
        # f1 macro é mais “justo” quando tem classes desbalanceadas
        metrics["f1_macro"] = float(f1_score(y_test, preds, average="macro"))
    else:
        mae = mean_absolute_error(y_test, preds)
        rmse = root_mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        metrics["mae"] = float(mae)
        metrics["rmse"] = float(rmse)
        metrics["r2"] = float(r2)

    return pipe, metrics
