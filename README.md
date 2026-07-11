# AI Resume Analyzer + Job Match Score

A Streamlit app that scores how well a resume matches a job description,
using sentence embeddings for semantic similarity plus a skill-keyword
overlap check.

## Tech Stack

| Layer          | Tool                                      |
|----------------|--------------------------------------------|
| Frontend       | Streamlit                                   |
| Backend        | Python                                      |
| AI Embeddings  | sentence-transformers (`all-MiniLM-L6-v2`)  |
| Resume Parsing | PyMuPDF (PDF), python-docx (DOCX)           |
| NLP            | spaCy (`en_core_web_sm`)                    |
| Similarity     | scikit-learn (cosine similarity)            |
| Deployment     | Streamlit Cloud or Render                   |

## Project Structure

```
resume_matcher/
├── app.py               # Streamlit UI
├── parser.py             # PDF/DOCX/TXT text extraction
├── skill_extractor.py    # spaCy + skill taxonomy matching
├── matcher.py             # sentence-transformers embeddings + cosine similarity
├── requirements.txt
└── README.md
```

## Local Setup

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the spaCy English model
python -m spacy download en_core_web_sm

# 4. Run the app
streamlit run app.py
```

The first run will also download the `all-MiniLM-L6-v2` sentence-transformers
model (~90MB) from Hugging Face automatically — this requires an internet
connection the first time; after that it's cached locally.

## How It Works

1. **Parsing** — `parser.py` extracts raw text from an uploaded resume/job
   description, handling PDF (PyMuPDF), DOCX (python-docx), or plain text.
2. **Skill extraction** — `skill_extractor.py` checks the text against a
   curated taxonomy of ~150 skills (programming languages, AI/ML, cloud,
   data, web dev, soft skills, etc.) and uses spaCy noun-chunking to surface
   extra candidate phrases not in the fixed list.
3. **Semantic similarity** — `matcher.py` embeds both texts with
   `all-MiniLM-L6-v2` and computes cosine similarity via scikit-learn.
4. **Match Score** — the semantic similarity score and skill-overlap score
   are blended (weights adjustable in the sidebar) into a single 0–100
   Match Score.

## Extending

- Add more terms to `SKILL_TAXONOMY` in `skill_extractor.py` for skills
  specific to the roles you're targeting.
- Swap in a different sentence-transformers model (e.g. a larger one) by
  changing the model name in `matcher.py`'s `get_model()`.
- Add authentication or a history/database layer if you want to track
  match scores across multiple applications over time.

## Deployment

### Streamlit Cloud
1. Push this project to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repo,
   and set `app.py` as the entry point.
3. Streamlit Cloud installs `requirements.txt` automatically. Add a
   `packages.txt` file (if needed) containing `spacy` isn't required since
   it's pip-installable, but you'll want a small `setup` step to download
   the spaCy model — add this to the top of `app.py` as a fallback:

   ```python
   import spacy
   try:
       spacy.load("en_core_web_sm")
   except OSError:
       import subprocess
       subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
   ```

### Render
1. Push to GitHub, create a new Web Service on Render pointing at the repo.
2. Build command: `pip install -r requirements.txt && python -m spacy download en_core_web_sm`
3. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
