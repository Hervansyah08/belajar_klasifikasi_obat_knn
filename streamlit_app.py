import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Belajar Klasifikasi Obat",
	page_icon = "💊" #untuk icon obat di title
)

# load ini untuk memanggil model
model = joblib.load("model_klasifikasi_obat.joblib")

st.title("💊 Belajar Klasifikasi Obat Dengan Algoritma KNN")
st.markdown("Aplikasi machine learning classification untuk rekomendasi obat dengan akurasi 92.50%")

st.divider()

umur = st.number_input(
    "Umur",
    min_value=0,
    max_value=120,
    value=30
)

jk = st.pills(
    "Jenis Kelamin",
    ["Pria", "Wanita"],
    default="Pria"
)

td = st.selectbox(
    "Tekanan Darah",
    ["LOW", "NORMAL", "HIGH"]
)

kolesterol = st.pills(
    "Kolesterol",
    ["NORMAL", "HIGH"],
    default="NORMAL"
)

na_to_k = st.number_input(
    "Rasio Sodium ke Kalium (Na_to_K)",
    min_value=0.0,
    max_value=38.25,
    value=10.0
)

st.divider()

jk_map = {
    "Pria": "M",
    "Wanita": "F"
}

# PREDIKSI
if st.button("🔍 Prediksi Obat", use_container_width=True):

    # Data harus SAMA seperti saat training
    data_input = pd.DataFrame({
        "Age": [umur],
        "Sex": [jk_map[jk]],
        "BP": [td],
        "Cholesterol": [kolesterol],
        "Na_to_K": [na_to_k]
    })

# label hasil prediksi
    label_map = {
    0: "Obat Y",
    1: "Obat A",
    2: "Obat B",
    3: "Obat C",
    4: "Obat X"
}

    # Prediksi
    hasil = model.predict(data_input)
    presentase = max(model.predict_proba(data_input)[0])

    # Tampilkan hasil
    st.success(f"💊 Rekomendasi obat: **{label_map[hasil[0]]}** dengan tingkat keyakinan **{presentase*100:.2f}%**")
    st.balloons()

st.divider()
st.caption("Dibuat dengan 💊 oleh **Akbar Hervansyah**")
