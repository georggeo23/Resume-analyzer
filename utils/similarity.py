"""
matcher.py
----------
Computes semantic similarity between a resume and a job description using
sentence-transformers embeddings (all-MiniLM-L6-v2) and scikit-learn's
cosine_similarity. Also combines this with skill-keyword overlap for a
final blended Match Score.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from utils.skills import extract_skills

_MODEL = None  # lazy-loaded singleton so the model only loads once per session


def get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL


@dataclass
class MatchResult:
    match_score: float
    semantic_score: float
    skill_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    extra_resume_skills: list[str]


def semantic_similarity(resume_text: str, job_text: str) -> float:
    """Embed both texts with MiniLM and return cosine similarity as 0-100."""
    model = get_model()
    embeddings = model.encode([resume_text, job_text], convert_to_numpy=True)
    sim = cosine_similarity(
        embeddings[0].reshape(1, -1), embeddings[1].reshape(1, -1)
    )[0][0]
    # Cosine similarity from sentence embeddings is typically 0-1 but can dip
    # slightly negative for very dissimilar text; clip for a clean 0-100 scale.
    return float(np.clip(sim, 0, 1) * 100)


def compute_match(
    resume_text: str,
    job_text: str,
    semantic_weight: float = 0.6,
    skill_weight: float = 0.4,
) -> MatchResult:
    """Blend semantic similarity with skill-keyword overlap into one score."""
    semantic_score = semantic_similarity(resume_text, job_text)

    resume_skills = extract_skills(resume_text)
    job_skills = extract_skills(job_text)

    matched = sorted(resume_skills & job_skills)
    missing = sorted(job_skills - resume_skills)
    extra = sorted(resume_skills - job_skills)

    skill_score = (len(matched) / len(job_skills) * 100) if job_skills else 100.0

    combined = semantic_score * semantic_weight + skill_score * skill_weight
    combined = float(np.clip(combined, 0, 100))

    return MatchResult(
        match_score=round(combined, 1),
        semantic_score=round(semantic_score, 1),
        skill_score=round(skill_score, 1),
        matched_skills=matched,
        missing_skills=missing,
        extra_resume_skills=extra,
    )