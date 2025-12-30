import pandas as pd

def predict_one():
    # depois a gente implementa a previsão aqui
    pass

def predict_batch(model, df_new: pd.DataFrame) -> pd.DataFrame:
    preds = model.predict(df_new)
    out = df_new.copy()
    out["prediction"] = preds
    return out
