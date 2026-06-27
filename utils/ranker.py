import logging

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


# ── Core similarity engine ────────────────────────────────────────────────────

def compute_similarity_scores(
    resume_texts: list[str],
    job_description: str,
    model: SentenceTransformer,
) -> list[float]:
    """Encode resumes and a job description using a SentenceTransformer model,
    then return semantic cosine similarity scores as percentages.

    All texts are encoded in a single batched forward pass for efficiency.
    Similarity is measured between each resume embedding and the job description
    embedding in the model's 384-dimensional vector space.

    Args:
        resume_texts:    Non-empty list of plain-text resume strings.
        job_description: Plain-text job description to rank against.
        model:           A loaded SentenceTransformer (e.g. all-MiniLM-L6-v2).

    Returns:
        List of float scores in [0.0, 100.0], one per resume, rounded to 2 d.p.
        Higher scores indicate stronger semantic similarity to the job description.

    Raises:
        ValueError: If resume_texts is empty or job_description is blank.
    """
    if not resume_texts:
        raise ValueError("resume_texts must not be empty.")
    if not job_description.strip():
        raise ValueError("job_description must not be blank.")

    logger.info("Encoding %d resume(s) + job description.", len(resume_texts))

    all_texts: list[str] = resume_texts + [job_description]
    embeddings: np.ndarray = model.encode(all_texts, show_progress_bar=False)

    resume_embeddings: np.ndarray = embeddings[:-1]
    jd_embedding: np.ndarray = embeddings[-1].reshape(1, -1)

    raw_scores: np.ndarray = cosine_similarity(resume_embeddings, jd_embedding).flatten()

    logger.info("Similarity computed. Raw scores: %s", raw_scores.round(4).tolist())

    return [round(float(s) * 100, 2) for s in raw_scores]


# ── Public ranking API ────────────────────────────────────────────────────────

def rank_resumes(
    resume_names: list[str],
    resume_texts: list[str],
    job_description: str,
    model: SentenceTransformer,
) -> list[dict[str, float | str]]:
    """Rank resumes against a job description using semantic similarity.

    Delegates embedding and scoring to compute_similarity_scores(), then
    pairs each score with its filename and sorts the results descending.

    Args:
        resume_names:    List of resume identifiers (e.g. filenames), parallel
                         to resume_texts.
        resume_texts:    List of plain-text resume strings extracted from PDFs.
        job_description: Plain-text job description to rank against.
        model:           A loaded SentenceTransformer (e.g. all-MiniLM-L6-v2).

    Returns:
        List of dicts sorted descending by semantic similarity score::

            [{"resume_name": "alice.pdf", "score": 87.54}, ...]

        Scores are percentages in [0.0, 100.0], rounded to 2 d.p.

    Raises:
        ValueError: If any input list is empty, resume_names and resume_texts
                    differ in length, or job_description is blank.
    """
    if not resume_names:
        raise ValueError("resume_names must not be empty.")
    if not resume_texts:
        raise ValueError("resume_texts must not be empty.")
    if len(resume_names) != len(resume_texts):
        raise ValueError(
            f"resume_names ({len(resume_names)}) and resume_texts "
            f"({len(resume_texts)}) must be the same length."
        )
    if not job_description.strip():
        raise ValueError("job_description must not be blank.")

    scores: list[float] = compute_similarity_scores(resume_texts, job_description, model)

    ranked: list[dict[str, float | str]] = sorted(
        [{"resume_name": name, "score": score} for name, score in zip(resume_names, scores)],
        key=lambda d: d["score"],
        reverse=True,
    )

    logger.info(
        "Ranking complete — %d resume(s). Top: '%s' (%.2f%%)",
        len(ranked), ranked[0]["resume_name"], ranked[0]["score"],
    )

    return ranked


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

    from models.embedding_model import get_embedding_model

    _names: list[str] = ["alice.pdf", "bob.pdf", "carol.pdf"]
    _texts: list[str] = [
        "Experienced Python developer with 5 years in machine learning and NLP pipelines.",
        "Marketing manager skilled in brand strategy, social media, and campaign analytics.",
        "Data scientist with expertise in deep learning, PyTorch, and AWS SageMaker.",
    ]
    _jd: str = (
        "We are hiring a senior machine learning engineer proficient in Python, "
        "NLP, and cloud-based model deployment on AWS."
    )

    _results = rank_resumes(_names, _texts, _jd, get_embedding_model())

    print("\n── Ranking Results ──────────────────────────────")
    for i, entry in enumerate(_results, start=1):
        print(f"  {i}. {entry['resume_name']:<20} {entry['score']:>6.2f}%")
