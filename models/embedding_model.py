from functools import lru_cache

try:
    from sentence_transformers import SentenceTransformer
except ImportError as e:
    raise ImportError(
        "sentence-transformers is not installed. Run: pip install sentence-transformers"
    ) from e

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the SentenceTransformer model.

    Returns:
        A cached SentenceTransformer instance for 'all-MiniLM-L6-v2'.

    Raises:
        RuntimeError: If the model fails to load (e.g. no internet on first run,
                      corrupted cache, or insufficient memory).
    """
    try:
        return SentenceTransformer(MODEL_NAME)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{MODEL_NAME}'. "
            "Ensure you have internet access on first run and enough memory (~80 MB). "
            f"Original error: {e}"
        ) from e


# Alias so callers can also use load_model()
load_model = get_embedding_model
