import io
import logging
import re
from typing import BinaryIO

try:
    import pdfplumber
    from pdfminer.pdfpage import PDFTextExtractionNotAllowed
except ImportError as exc:
    raise ImportError(
        "pdfplumber is not installed. Run: pip install pdfplumber"
    ) from exc


logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB


def _clean_text(text: str) -> str:
    """
    Normalize whitespace and remove excessive blank lines.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text.
    """
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_pdf(pdf_file: BinaryIO) -> str:
    """
    Extract text from a PDF file.

    Supports:
    - Standard PDFs
    - Empty PDFs
    - Corrupted PDFs
    - Password-protected PDFs

    Limitations:
    - OCR is not supported
    - Image-only PDFs will return an empty string

    Args:
        pdf_file: Binary PDF file object.

    Returns:
        Extracted and cleaned text.
        Returns empty string if extraction fails.
    """

    filename = getattr(pdf_file, "name", "unknown")

    try:
        raw_bytes = pdf_file.read()

        # Reset pointer for potential reuse
        try:
            pdf_file.seek(0)
        except Exception:
            pass

    except Exception as exc:
        logger.error("[%s] Failed to read file: %s", filename, exc)
        return ""

    if not raw_bytes:
        logger.warning("[%s] Empty PDF file.", filename)
        return ""

    if len(raw_bytes) > MAX_PDF_BYTES:
        logger.warning(
            "[%s] File size exceeds %d MB limit.",
            filename,
            MAX_PDF_BYTES // (1024 * 1024),
        )
        return ""

    try:
        with io.BytesIO(raw_bytes) as buffer:
            with pdfplumber.open(buffer) as pdf:

                extracted_pages = []

                for page in pdf.pages:
                    page_text = page.extract_text()

                    if page_text:
                        extracted_pages.append(page_text)

    except PDFTextExtractionNotAllowed:
        logger.warning(
            "[%s] PDF is password protected.",
            filename,
        )
        return ""

    except Exception as exc:
        logger.error(
            "[%s] PDF parsing failed: %s",
            filename,
            exc,
        )
        return ""

    combined_text = "\n".join(extracted_pages)

    if not combined_text.strip():
        logger.warning(
            "[%s] No extractable text found. "
            "Possible scanned/image-only PDF.",
            filename,
        )
        return ""

    return _clean_text(combined_text)