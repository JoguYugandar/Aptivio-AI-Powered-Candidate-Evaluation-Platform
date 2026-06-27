# Resume Intelligence System — Week 1

A semantic resume ranking application that ranks PDF resumes against a job description using sentence embeddings and cosine similarity.

---

## Quick Start

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## Project Structure

```
resume-ranking/
├── app.py                  # Streamlit UI
├── requirements.txt
├── README.md
├── .gitignore
├── models/
│   ├── __init__.py
│   └── embedding_model.py  # Loads and caches SentenceTransformer
├── utils/
│   ├── __init__.py
│   ├── pdf_parser.py       # Extracts text from PDFs
│   └── ranker.py           # Embedding + cosine similarity pipeline
└── data/                   # Drop sample PDFs here (not committed)
```

---

## Ranking Pipeline

```
PDF Resumes  ──►  pdfplumber  ──►  Raw Text
                                       │
Job Description ──────────────────────┤
                                       ▼
                          SentenceTransformer.encode()
                                       │
                                       ▼
                          Cosine Similarity (sklearn)
                                       │
                                       ▼
                          Sorted DataFrame  ──►  Streamlit UI
```

1. `pdf_parser.py` extracts raw text from each uploaded PDF.
2. `ranker.py` encodes all texts (resumes + job description) in one batched call.
3. Cosine similarity is computed between each resume embedding and the job description embedding.
4. Results are sorted descending by score and returned as a DataFrame.
5. `app.py` renders the scores as progress bars and a results table.

---

## Why Embeddings Instead of TF-IDF?

| | TF-IDF | Sentence Embeddings |
|---|---|---|
| Matching | Exact keyword overlap | Semantic meaning |
| Example | "engineer" ≠ "developer" | "engineer" ≈ "developer" |
| Context | None | Full sentence context |
| Synonyms | Missed | Captured |
| Model size | None (statistical) | ~80 MB |

TF-IDF ranks a resume with the word "developer" as zero match for a job posting that says "engineer" — even if they mean the same role. Sentence embeddings map both words into a shared vector space where semantically similar words are close together.

---

## Tech Stack

| Package | Purpose |
|---|---|
| `streamlit` | Web UI |
| `sentence-transformers` | Generate semantic embeddings |
| `pdfplumber` | Extract text from PDFs |
| `scikit-learn` | Cosine similarity |
| `pandas` | Results table |
| `numpy` | Array operations |

---

## Model

`all-MiniLM-L6-v2` — a lightweight, fast, and accurate sentence embedding model from Hugging Face. Produces 384-dimensional vectors. Downloaded automatically on first run (~80 MB).
