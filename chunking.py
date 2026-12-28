from pathlib import Path
import pymupdf

PDF_PATH = Path("documents/sample.pdf")
CHUNK_SIZE = 50
OVERLAP = 10


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Read a PDF file and return all extracted text as a single string."""
    pages_text = []
    with pymupdf.open(pdf_path) as doc:
        for page in doc:
            pages_text.append(page.get_text())
    return "\n".join(pages_text)


def create_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Split text into overlapping chunks measured in words."""
    words = text.split()
    step = chunk_size - overlap
    chunks = []

    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break

    return chunks


if __name__ == "__main__":
    if not PDF_PATH.exists():
        print(f"File not found: {PDF_PATH}")
        raise SystemExit(1)

    full_text = extract_text_from_pdf(PDF_PATH)
    chunks = create_chunks(full_text)

    print(f"Total words: {len(full_text.split())}")
    print(f"Total chunks: {len(chunks)}\n")

    for number, chunk in enumerate(chunks, start=1):
        word_count = len(chunk.split())
        print(f"--- Chunk {number} ({word_count} words) ---")
        print(chunk)
        print()
