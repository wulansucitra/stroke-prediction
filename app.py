import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Risiko Stroke", page_icon="🧠")
st.title("Prediksi Risiko Stroke")
st.write("Isi data pasien, lalu model memperkirakan risiko stroke. Ini alat bantu skrining, bukan diagnosis medis.")

@st.cache_resource
def muat():
    return joblib.load("model_stroke.joblib")
model = muat()

c1, c2 = st.columns(2)
gender = c1.selectbox("Jenis kelamin", ["Male", "Female", "Other"])
age = c1.number_input("Usia", 1, 110, 50)
hyper = c1.selectbox("Hipertensi", ["Tidak", "Ya"])
heart = c1.selectbox("Penyakit jantung", ["Tidak", "Ya"])
married = c1.selectbox("Pernah menikah", ["Yes", "No"])
work = c2.selectbox("Jenis pekerjaan", ["Private", "Self-employed", "Govt_job", "children", "Never_worked"])
resid = c2.selectbox("Tempat tinggal", ["Urban", "Rural"])
glu = c2.number_input("Rata-rata kadar glukosa (mg/dL)", 40.0, 400.0, 100.0)
bmi_tahu = c2.checkbox("BMI diketahui", value=True)
bmi = c2.number_input("BMI", 10.0, 70.0, 25.0, disabled=not bmi_tahu)
smoke = c2.selectbox("Status merokok", ["never smoked", "formerly smoked", "smokes", "Unknown"])

if st.button("Prediksi"):
    x = pd.DataFrame([{"gender": gender, "age": age, "hypertension": int(hyper == "Ya"),
                       "heart_disease": int(heart == "Ya"), "ever_married": married, "work_type": work,
                       "residence_type": resid, "avg_glucose_level": glu,
                       "bmi": bmi if bmi_tahu else np.nan, "smoking_status": smoke,
                       "bmi_kosong": 0 if bmi_tahu else 1}])
    p = float(model.predict_proba(x)[0, 1])
    st.metric("Probabilitas stroke menurut model", f"{p:.1%}")
    if model.predict(x)[0] == 1:
        st.error("Prediksi: BERISIKO STROKE. Disarankan konsultasi ke tenaga medis.")
    else:
        st.success("Prediksi: risiko rendah.")
    st.caption("Model dilatih pada data yang sangat tidak seimbang; precision rendah, hasil hanya perkiraan.")
