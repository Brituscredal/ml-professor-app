import pandas as pd
import hashlib

def basic_profile(df: pd.DataFrame) -> dict:
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "nulls_total": int(df.isna().sum().sum()),
    }

def dataset_signature(df: pd.DataFrame, sample_rows: int = 50) -> str:
    """
    Assinatura simples do dataset para detectar mudanças.
    Usa: colunas + dtypes + amostra das primeiras linhas.
    """
    head = df.head(sample_rows).copy()

    # transforma tudo em string pra evitar diferenças por tipo/NaN
    payload = (
        str(list(df.columns)) +
        str([str(t) for t in df.dtypes]) +
        head.astype(str).to_csv(index=False)
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()
