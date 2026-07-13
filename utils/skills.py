"""
skill_extractor.py
-------------------
Uses spaCy for text cleanup/lemmatization and a curated skill taxonomy to
identify which skills appear in a resume or job description. Also pulls
out spaCy noun-chunks as candidate "extra" keywords, to catch role-specific
jargon that isn't in the fixed taxonomy.
"""

from __future__ import annotations

import re

import spacy

_NLP = None  # lazy-loaded singleton


def get_nlp():
    """Load the spaCy model once and reuse it (loading is the slow part)."""
    global _NLP
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


# --------------------------------------------------------------------
# Skill taxonomy - extend this list with role-specific terms as needed
# --------------------------------------------------------------------
SKILL_TAXONOMY: dict[str, list[str]] = {
    "programming_languages": [
        "python", "java", "javascript", "typescript", "c++", "c#", "go", "golang",
        "rust", "sql", "r", "scala", "kotlin", "swift", "php", "ruby", "matlab",
    ],
    "ai_ml": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "llm", "large language model", "rag", "retrieval augmented generation",
        "langchain", "openai api", "amazon bedrock", "vector embeddings",
        "tensorflow", "pytorch", "scikit-learn", "hugging face", "transformers",
        "computer vision", "generative ai", "prompt engineering", "fine-tuning",
        "neural network", "reinforcement learning", "sentence-transformers", "spacy",
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform",
        "ci/cd", "jenkins", "github actions", "cloudformation", "lambda",
        "microservices", "linux", "bash", "devops", "streamlit", "render",
    ],
    "data": [
        "pandas", "numpy", "spark", "hadoop", "etl", "data pipeline", "airflow",
        "power bi", "tableau", "excel", "data warehouse", "snowflake", "sql server",
        "postgresql", "mongodb", "nosql", "data visualization",
    ],
    "web_dev": [
        "react", "node.js", "next.js", "html", "css", "rest api", "graphql",
        "django", "flask", "fastapi", "vue", "angular",
    ],
    "ai_enablement_communication": [
        "microsoft copilot", "google gemini", "claude", "chatgpt", "ai adoption",
        "change management", "stakeholder management", "training", "documentation",
        "cross-functional", "non-technical audience",
    ],
    "logistics_warehouse": [
        "shipping", "receiving", "inventory management", "forklift", "material handler",
        "warehouse management system", "wms", "parcel sorting", "supply chain",
        "quality control", "safety compliance",
    ],
    "soft_skills": [
        "communication", "leadership", "teamwork", "problem solving", "collaboration",
        "project management", "agile", "scrum", "time management", "adaptability",
        "critical thinking", "attention to detail",
    ],
}

ALL_SKILLS = sorted(
    {s.lower() for group in SKILL_TAXONOMY.values() for s in group},
    key=len,
    reverse=True,
)


def clean_text(text: str) -> str:
    """Lowercase + collapse whitespace. Cheap normalization before matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def extract_skills(text: str) -> set[str]:
    """Return the set of taxonomy skills that appear in `text`."""
    norm = clean_text(text)
    found = set()
    for skill in ALL_SKILLS:
        pattern = r"(?<![a-zA-Z0-9])" + re.escape(skill) + r"(?![a-zA-Z0-9])"
        if re.search(pattern, norm):
            found.add(skill)
    return found


def extract_candidate_phrases(text: str, max_phrases: int = 25) -> list[str]:
    """
    Use spaCy noun-chunks to surface candidate keywords/skills that aren't
    in the fixed taxonomy (e.g. a niche tool or role-specific term).
    Filters out very short or generic chunks.
    """
    nlp = get_nlp()
    doc = nlp(text[:100_000])  # guard against huge documents

    stop_generic = {
        "experience", "years", "work", "team", "role", "candidate", "ability",
        "knowledge", "skills", "job", "company", "opportunity",
    }

    seen = set()
    phrases = []
    for chunk in doc.noun_chunks:
        phrase = chunk.text.strip().lower()
        phrase = re.sub(r"^(the|a|an|this|our|your|these)\s+", "", phrase)
        if (
            2 <= len(phrase) <= 40
            and phrase not in seen
            and phrase not in stop_generic
            and not phrase.isdigit()
        ):
            seen.add(phrase)
            phrases.append(phrase)
        if len(phrases) >= max_phrases:
            break
    return phrases


def lemmatize_for_display(text: str) -> str:
    """Light lemmatization, mostly used for cleaning free-text summaries."""
    nlp = get_nlp()
    doc = nlp(text[:100_000])
    return " ".join(tok.lemma_ for tok in doc if not tok.is_space)