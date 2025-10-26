import streamlit as st
import pandas as pd
import numpy as np
import joblib
from gtts import gTTS
import os
import tempfile
import plotly.express as px

# -------------------------
# Load the trained model
# -------------------------
model = joblib.load('parkinsons_model.pkl')

# -------------------------
# Streamlit Page Config
# -------------------------
st.set_page_config(
    page_title="Parkinson’s Disease Prediction App",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Parkinson’s Disease Prediction App")
st.write("This web app predicts the **severity of Parkinson’s Disease** based on input voice or health data. Upload your data below and click *Predict* to see the result.")

# -------------------------
# File Upload Section
# -------------------------
uploaded_file = st.file_uploader("📂 Upload your test data (CSV file)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("📊 Uploaded Data Preview:")
    st.dataframe(data.head())

    if st.button("🔍 Predict"):
        # Make predictions
        predictions = model.predict(data)
        probabilities = model.predict_proba(data)

        # Create readable results
        label_map = {0: "Healthy", 1: "Mild", 2: "Severe"}  # adjust according to your dataset
        predicted_labels = [label_map[p] for p in predictions]

        st.success("✅ Prediction Complete!")

        # Show prediction results
        for i, pred in enumerate(predicted_labels):
            st.write(f"🧾 Sample {i+1}: **{pred}**")
            confidence = np.max(probabilities[i]) * 100
            st.write(f"Confidence: {confidence:.2f}%")

        # -------------------------
        # Plot probabilities
        # -------------------------
        prob_df = pd.DataFrame(probabilities, columns=[label_map[i] for i in range(probabilities.shape[1])])
        fig = px.bar(prob_df.T, title="Prediction Probability Chart", labels={'index': 'Class', 'value': 'Probability'})
        st.plotly_chart(fig)

        # -------------------------
        # Voice Output
        # -------------------------
        result_text = f"The prediction result is {predicted_labels[0]} with {confidence:.2f} percent confidence."
        tts = gTTS(result_text)
        temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tts.save(temp_audio.name)
        st.audio(temp_audio.name, format="audio/mp3")

else:
    st.info("⬆️ Please upload a CSV file to continue.")

st.markdown("---")
st.caption("Developed with ❤️ using Streamlit & Machine Learning")
