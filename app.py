import streamlit as st

from src.data_source import load_from_csv
from src.validate import basic_profile, dataset_signature
from src.model_store import model_exists, get_last_signature, set_last_signature
from src.agent import decide
from src.train import train_baseline
from src.model_store import save_model
from src.model_store import save_metadata, load_metadata
from src.logger import log_event
from src.model_store import load_model
from src.predict import predict_batch
from src.logger import log_prediction_batch



st.title("ML App Professor — Dados + Decisão do Agente")

arquivo = st.file_uploader("Envie seu CSV", type=["csv"])

has_model = model_exists()

if arquivo is None:
    st.info("Envie um CSV para o agente analisar e decidir a ação.")
    st.write(f"Modelo salvo? {has_model}")
    st.stop()

df = load_from_csv(arquivo)

st.subheader("Prévia do dataset")
st.dataframe(df.head(10), use_container_width=True)

perfil = basic_profile(df)
st.subheader("Perfil rápido")
st.json(perfil)

sig_atual = dataset_signature(df)
sig_anterior = get_last_signature()

data_changed = (sig_anterior is not None) and (sig_anterior != sig_atual)
acao = decide(has_model=has_model, data_changed=data_changed)

st.subheader("Decisão do agente")
st.write(f"Modelo salvo? **{has_model}**")
st.write(f"Dataset mudou? **{data_changed}**")
st.success(f"Ação decidida: **{acao}**")

with st.expander("Detalhes da assinatura"):
    st.write("Assinatura atual:", sig_atual)
    st.write("Assinatura anterior:", sig_anterior)

if st.button("Salvar assinatura do dataset (para comparação futura)"):
    set_last_signature(sig_atual)
    st.toast("Assinatura salva em models/metadata.json ✅")

# botão Treinar + salvar + métricas
st.subheader("Treino do baseline")

target_col = st.selectbox("Escolha a coluna alvo (target)", options=list(df.columns))

if st.button("Treinar baseline agora"):
    model, metrics = train_baseline(df, target_col=target_col)

    # salva o modelo
    save_model(model)

    # salva metadata
    meta = load_metadata()
    meta["dataset_signature"] = sig_atual
    meta["last_train_metrics"] = metrics
    save_metadata(meta)

    # log do treino
    log_event("train", {"metrics": metrics})

    st.success("Modelo treinado e salvo em models/model.joblib ✅")
    st.json(metrics)

# Previsão

st.divider()
st.subheader("Previsão em lote (CSV)")

if not has_model:
    st.warning("Ainda não existe modelo salvo. Treine primeiro para liberar previsões.")
else:
    arquivo_pred = st.file_uploader("Envie um CSV para prever (sem a coluna alvo)", type=["csv"], key="pred_csv")

    if arquivo_pred is not None:
        df_new = load_from_csv(arquivo_pred)

        st.write("Prévia do arquivo de previsão:")
        st.dataframe(df_new.head(10), use_container_width=True)

        if st.button("Prever agora"):
            model = load_model()
            df_out = predict_batch(model, df_new)

            st.success("Previsões geradas ✅")
            st.dataframe(df_out.head(20), use_container_width=True)

            # log simples
            log_prediction_batch(rows=len(df_out), payload={"note": "batch_prediction"})

            # download
            csv_bytes = df_out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Baixar CSV com previsões",
                data=csv_bytes,
                file_name="predicoes.csv",
                mime="text/csv"
            )
