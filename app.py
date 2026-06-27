import logging

import pandas as pd
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from models.embedding_model import get_embedding_model
from utils.pdf_parser import extract_text_from_pdf
from utils.ranker import rank_resumes

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Resume Intelligence System",
    page_icon="🧠",
    layout="centered",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Project Information")
    st.write("Model: all-MiniLM-L6-v2")
    st.write("Embedding Size: 384")
    st.write("Similarity: Cosine Similarity")
    st.write("Version: Week 1 MVP")
    st.success("Semantic Resume Ranking")

# ── Header ────────────────────────────────────────────────────────────────────

st.title("🧠 AI Resume Intelligence System")
st.caption("Semantic resume ranking powered by Sentence Transformers · all-MiniLM-L6-v2")
st.divider()

# ── Inputs ────────────────────────────────────────────────────────────────────

uploaded_files: list[UploadedFile] = st.file_uploader(
    "📎 Upload Resumes (PDF)",
    type="pdf",
    accept_multiple_files=True,
    help="Upload one or more PDF resumes to rank against the job description.",
)

job_description: str = st.text_area(
    "📋 Job Description",
    placeholder="Paste the full job description here...",
    height=200,
    help="The resumes will be semantically ranked against this text.",
)

st.divider()

# ── Pipeline helpers ──────────────────────────────────────────────────────────


def _extract_resumes(
    files: list[UploadedFile],
) -> tuple[dict[str, str], list[str]]:
    """Extract text from each uploaded PDF file.

    Args:
        files: List of Streamlit UploadedFile objects.

    Returns:
        A tuple of:
        - resume_texts: dict mapping filename → extracted text (non-empty only)
        - failed: list of filenames that yielded no extractable text
    """
    resume_texts: dict[str, str] = {}
    failed: list[str] = []

    for file in files:
        logger.info("Extracting text from '%s'.", file.name)
        text = extract_text_from_pdf(file)
        if text:
            resume_texts[file.name] = text
        else:
            failed.append(file.name)
            logger.warning("No text extracted from '%s' — skipping.", file.name)

    return resume_texts, failed


def _render_results(results: list[dict[str, float | str]]) -> None:
    """Render ranked resume results as score cards and a summary table.

    Args:
        results: Sorted list of dicts with keys 'resume_name' and 'score',
                 as returned by rank_resumes(). Scores are in [0.0, 100.0].
    """
    medals: dict[int, str] = {1: "🥇", 2: "🥈", 3: "🥉"}

    for rank, entry in enumerate(results, start=1):
        name: str = str(entry["resume_name"])
        score: float = float(entry["score"])
        medal: str = medals.get(rank, "🔹")
        score_color: str = (
            "#2ecc71" if score >= 70 else "#e67e22" if score >= 40 else "#e74c3c"
        )

        with st.container():
            col_rank, col_name, col_score = st.columns([1, 5, 2])
            col_rank.markdown(f"### {medal} #{rank}")
            col_name.markdown(f"**{name}**")
            col_score.markdown(
                f"<div style='text-align:right; font-size:1.2rem; font-weight:600;"
                f"color:{score_color}'>{score:.2f}%</div>",
                unsafe_allow_html=True,
            )
            st.progress(score / 100)

        if rank < len(results):
            st.divider()

    with st.expander("📊 View full results table"):
        display_df = pd.DataFrame(
            {
                "Rank": range(1, len(results) + 1),
                "Resume": [str(r["resume_name"]) for r in results],
                "Score (%)": [float(r["score"]) for r in results],
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)


# ── Main action ───────────────────────────────────────────────────────────────

if st.button("🚀 Rank Resumes", type="primary", use_container_width=True):

    # ── Validation ────────────────────────────────────────────────────────────

    if not uploaded_files:
        st.warning("⚠️ Please upload at least one PDF resume.")
        st.stop()

    if not job_description.strip():
        st.warning("⚠️ Please enter a job description.")
        st.stop()

    # ── Step 1: Extract text ──────────────────────────────────────────────────

    with st.spinner("📄 Extracting text from PDFs..."):
        resume_texts, failed = _extract_resumes(uploaded_files)

    if failed:
        st.warning(
            f"⚠️ Could not extract text from {len(failed)} file(s): "
            f"{', '.join(failed)}. "
            "These may be scanned, image-only, or password-protected PDFs."
        )

    if not resume_texts:
        st.error("❌ No readable resumes found. Please upload valid, text-based PDF files.")
        st.stop()

    # ── Step 2: Load model ────────────────────────────────────────────────────

    with st.spinner("🧠 Loading embedding model..."):
        try:
            model = get_embedding_model()
            logger.info("Embedding model loaded successfully.")
        except RuntimeError as e:
            st.error(f"❌ Failed to load the embedding model: {e}")
            logger.error("Model loading failed: %s", e)
            st.stop()

    # ── Step 3: Rank resumes ──────────────────────────────────────────────────

    with st.spinner(f"⚙️ Ranking {len(resume_texts)} resume(s)..."):
        try:
            names: list[str] = list(resume_texts.keys())
            texts: list[str] = list(resume_texts.values())

            if not texts:
                st.error("❌ No valid resumes found.")
                st.stop()

            results = rank_resumes(names, texts, job_description, model)
            logger.info("Ranking complete. %d resume(s) ranked.", len(results))
        except ValueError as e:
            st.error(f"❌ Ranking failed: {e}")
            logger.error("Ranking error: %s", e)
            st.stop()

    # ── Step 4: Display results ───────────────────────────────────────────────

    st.success(f"✅ Successfully ranked {len(results)} resume(s).")
    st.subheader("🏆 Ranking Results")
    st.divider()

    _render_results(results)

# ── Footer ────────────────────────────────────────────────────────────────────

st.caption(
    "Built with Streamlit, Sentence Transformers, "
    "Semantic Search, and Cosine Similarity."
)
