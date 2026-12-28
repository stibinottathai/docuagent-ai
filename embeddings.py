from sentence_transformers import SentenceTransformer

from chunking import PDF_PATH, create_chunks, extract_text_from_pdf

MODEL_NAME = "all-MiniLM-L6-v2"


def generate_embeddings(chunks: list[str], model_name: str = MODEL_NAME):
    """Generate an embedding vector for each text chunk."""
    print(f"Loading model: {model_name}...")
    model = SentenceTransformer(model_name)
    return model.encode(chunks)


if __name__ == "__main__":
    if not PDF_PATH.exists():
        print(f"File not found: {PDF_PATH}")
        raise SystemExit(1)

    # Get text chunks from our existing chunking module
    full_text = extract_text_from_pdf(PDF_PATH)
    chunks = create_chunks(full_text)

    # Generate an embedding vector for each chunk
    embeddings = generate_embeddings(chunks)

    print(f"\nGenerated {len(embeddings)} embeddings.\n")

    for number, embedding in enumerate(embeddings, start=1):
        first_five = [round(float(value), 4) for value in embedding[:5]]
        print(f"Chunk {number} | Dimensions: {len(embedding)} | First 5 values: {first_five}")
