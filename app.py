import streamlit as st
import pandas as pd
import plotly.express as px
from transformers import pipeline
from gtts import gTTS
import os
import io
from PyPDF2 import PdfReader
from PIL import Image
import pytesseract

# Load summarizer model
summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    framework="pt"
)

st.set_page_config(page_title="MedSummarize – AI Medical Report Summarizer", layout="wide")

# Sidebar
st.sidebar.title("⚙️ Options")
dark_mode = st.sidebar.toggle("🌙 Dark Mode")
export_history = st.sidebar.button("📤 Export History")

# Header
st.markdown(
    """
    <h1 style="text-align:center; color:#4CAF50;">🏥 MedSummarize – AI Medical Report Summarizer</h1>
    <p style="text-align:center;">Summarize medical research papers, prescriptions & reports in <b>Doctor Mode</b> or <b>Patient Mode</b>.</p>
    """, unsafe_allow_html=True
)

# Mode Selection
mode = st.radio("Choose Mode:", ["Doctor Mode", "Patient Mode"])


# File/Text Upload
uploaded_files = st.file_uploader("📂 Upload files (PDF/TXT/Images) or paste text", type=["pdf", "txt", "png", "jpg", "jpeg"], accept_multiple_files=True)
input_text = st.text_area("✍️ Or paste your text here:")

# Extract text
def extract_text(file):
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        return " ".join([p.extract_text() for p in reader.pages if p.extract_text()])
    elif file.name.endswith(".txt"):
        return file.read().decode("utf-8")
    elif file.name.endswith((".png", ".jpg", ".jpeg")):
        img = Image.open(file)
        return pytesseract.image_to_string(img)
    return ""

all_texts = []
if uploaded_files:
    for f in uploaded_files:
        all_texts.append(extract_text(f))
if input_text:
    all_texts.append(input_text)

# Summarization Modes
if all_texts:
    for idx, text in enumerate(all_texts, 1):
        st.subheader(f"📄 Document {idx}")
        if len(text) < 50:
            st.warning("Text too short for summarization.")
            continue
        with st.spinner("Summarizing..."):
            doctor_summary = summarizer(text, max_length=150, min_length=60, do_sample=False)[0]['summary_text']
            patient_summary = summarizer(text, max_length=80, min_length=40, do_sample=False)[0]['summary_text']

                # --- Display only according to mode ---
        if mode == "Doctor Mode":
            st.subheader("👨‍⚕️ Doctor Summary")
            st.write(doctor_summary)
            tts_doctor = gTTS(doctor_summary)
            tts_doctor.save("doctor.mp3")
            st.audio("doctor.mp3")


        elif mode == "Patient Mode":
            st.subheader("🧑‍🤝‍🧑 Patient Summary")
            st.write(patient_summary)
            tts_patient = gTTS(patient_summary)
            tts_patient.save("patient.mp3")
            st.audio("patient.mp3")




        # Entity highlighting (very simple demo)
        conditions = ["cancer", "diabetes", "asthma", "fever"]
        found = [c for c in conditions if c.lower() in text.lower()]
        if found:
            st.write("🔎 **Detected Conditions:**", ", ".join(found))

# History & Export
if export_history:
    history = pd.DataFrame({"Document": list(range(1, len(all_texts)+1)), "Length": [len(t) for t in all_texts]})
    history.to_excel("history.xlsx", index=False)
    st.success("✅ Exported history to `history.xlsx`")
    with open("history.xlsx", "rb") as f:
        st.download_button("⬇️ Download Excel", f, "history.xlsx")
