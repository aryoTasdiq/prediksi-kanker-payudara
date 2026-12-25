import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Prediksi Kanker Payudara")
paket = joblib.load("model.joblib")
model = paket["pipeline"]

st.title("Prediksi Diagnosis Kanker Payudara")
st.caption(f"Model: {paket['nama']}. Untuk keperluan akademik, bukan alat diagnosis medis.")

with st.form("input"):
    kolom = st.columns(2)
    data = {}
    for i, f in enumerate(paket["fitur"]):
        lo, med, hi = paket["rentang"][f]
        data[f] = kolom[i % 2].number_input(f, min_value=0.0, value=med, format="%.4f",
                                             help=f"Rentang data latih: {lo:.4f} - {hi:.4f}")
    kirim = st.form_submit_button("Prediksi")

if kirim:
    X = pd.DataFrame([data])
    luar = [f for f, v in data.items() if not paket["rentang"][f][0] <= v <= paket["rentang"][f][2]]
    if luar:
        st.warning("Di luar rentang data latih: " + ", ".join(luar))
    if model.predict(X)[0] == 1:
        st.error("Hasil prediksi: GANAS (malignant)")
    else:
        st.success("Hasil prediksi: JINAK (benign)")
    if hasattr(model, "predict_proba"):
        st.write(f"Probabilitas ganas: {model.predict_proba(X)[0, 1]:.1%}")
