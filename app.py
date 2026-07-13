"""
app.py
------
Streamlit frontend for the AI Resume Analyzer + Job Match Score tool.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import subprocess

import streamlit as st

# Ensure the spaCy model is available (handles first-run on Streamlit Cloud/Render,
# where `python -m spacy download` may not have been run as a separate build step).
import spacy
try:
    spacy.load("en_core_web_sm")
except OSError:
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"], check=True)

from utils.parser import extract_text
from utils.similarity import compute_match
from utils.skills import extract_candidate_phrases

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="🎯",
    layout="wide",
)

# --------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------
with st.sidebar:
    st.title("🎯 AI Resume Analyzer")
    st.markdown(
        "Upload your resume and a job description to get a **match score** "
        "powered by sentence embeddings and skill-keyword matching."
    )
    st.markdown("---")
    st.markdown("**Tech stack**")
    st.markdown(
        "- Frontend: Streamlit\n"
        "- Embeddings: sentence-transformers (`all-MiniLM-L6-v2`)\n"
        "- Parsing: PyMuPDF / python-docx\n"
        "- NLP: spaCy\n"
        "- Similarity: scikit-learn cosine similarity"
    )
    st.markdown("---")
    semantic_weight = st.slider(
        "Semantic similarity weight", 0.0, 1.0, 0.6, 0.05,
        help="How much the overall score weighs meaning/similarity vs. exact skill-keyword overlap.",
    )
    skill_weight = 1.0 - semantic_weight
    st.caption(f"Skill overlap weight: {skill_weight:.2f}")

# --------------------------------------------------------------------
# Main layout
# --------------------------------------------------------------------
st.title("AI Resume Analyzer + Job Match Score")
st.write("Upload a resume and a job posting below, then click **Analyze Match**.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Resume")
    resume_file = st.file_uploader(
        "Upload resume (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"], key="resume"
    )
    resume_text_input = st.text_area(
        "...or paste resume text here", height=200, key="resume_text"
    )

with col2:
    st.subheader("💼 Job Description")
    job_file = st.file_uploader(
        "Upload job description (PDF, DOCX, or TXT)", type=["pdf", "docx", "txt"], key="job"
    )
    job_text_input = st.text_area(
        "...or paste job description here", height=200, key="job_text"
    )

analyze_clicked = st.button("🔍 Analyze Match", type="primary", use_container_width=True)


def resolve_text(uploaded_file, pasted_text: str) -> str:
    """Prefer an uploaded file; fall back to pasted text."""
    if uploaded_file is not None:
        return extract_text(uploaded_file.name, uploaded_file.getvalue())
    return pasted_text.strip()


if analyze_clicked:
    resume_text = resolve_text(resume_file, resume_text_input)
    job_text = resolve_text(job_file, job_text_input)

    if not resume_text or not job_text:
        st.error("Please provide both a resume and a job description (upload a file or paste text).")
    else:
        with st.spinner("Embedding text and computing match score..."):
            result = compute_match(
                resume_text, job_text,
                semantic_weight=semantic_weight, skill_weight=skill_weight,
            )
            extra_job_phrases = extract_candidate_phrases(job_text, max_phrases=15)

        st.markdown("---")

        # ---- Score header ----
        score_col, gauge_col = st.columns([1, 2])
        with score_col:
            st.metric("Overall Match Score", f"{result.match_score:.0f} / 100")
            st.metric("Semantic Similarity", f"{result.semantic_score:.0f} / 100")
            st.metric("Skill Keyword Overlap", f"{result.skill_score:.0f} / 100")
        with gauge_col:
            st.progress(min(int(result.match_score), 100) / 100)
            if result.match_score >= 75:
                st.success("Strong match! This resume aligns well with the job posting.")
            elif result.match_score >= 50:
                st.warning("Moderate match. Consider tailoring your resume further.")
            else:
                st.error("Low match. Significant tailoring recommended before applying.")

        st.markdown("---")

        # ---- Skill breakdown ----
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown("### ✅ Matched Skills")
            if result.matched_skills:
                for s in result.matched_skills:
                    st.markdown(f"- {s}")
            else:
                st.caption("No overlapping taxonomy skills found.")

        with s2:
            st.markdown("### ❌ Missing Skills")
            if result.missing_skills:
                for s in result.missing_skills:
                    st.markdown(f"- {s}")
            else:
                st.caption("Great coverage — nothing missing!")

        with s3:
            st.markdown("### ➕ Extra Resume Skills")
            st.caption("On your resume but not mentioned in the posting")
            if result.extra_resume_skills:
                for s in result.extra_resume_skills:
                    st.markdown(f"- {s}")
            else:
                st.caption("None found.")

        if extra_job_phrases:
            st.markdown("---")
            st.markdown("### 🔑 Other Notable Phrases in the Job Posting")
            st.caption("Extracted via spaCy noun-chunking — may include role-specific jargon not in our skill list.")
            st.write(", ".join(extra_job_phrases))

        st.markdown("---")
        st.download_button(
            "📥 Download Report (Markdown)",
            data=(
                f"# Resume Match Report\n\n"
                f"**Overall Match Score:** {result.match_score:.0f}/100\n\n"
                f"- Semantic Similarity: {result.semantic_score:.0f}/100\n"
                f"- Skill Keyword Overlap: {result.skill_score:.0f}/100\n\n"
                f"## Matched Skills\n" + "\n".join(f"- {s}" for s in result.matched_skills) + "\n\n"
                f"## Missing Skills\n" + "\n".join(f"- {s}" for s in result.missing_skills) + "\n\n"
                f"## Extra Resume Skills\n" + "\n".join(f"- {s}" for s in result.extra_resume_skills) + "\n"
            ),
            file_name="resume_match_report.md",
            mime="text/markdown",
        )
else:
    st.info("Upload or paste a resume and job description, then click **Analyze Match** to get started.")