import streamlit as st

st.title("AI Resume Analyzer")

resume = st.file_uploader(
    "Upload Resume",
    type=["pdf","docx"]
)

job = st.text_area(
    "Paste Job Description"
)
