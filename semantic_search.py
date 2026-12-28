import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"
MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K = 3


def search_documents(question: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve the top matching chunks from ChromaDB for a question."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except Exception:
        print(f"Collection '{COLLECTION_NAME}' not found in '{CHROMA_DB_PATH}'.")
        print("Run vector_store.py first to create and populate it.")
        raise SystemExit(1)

    print(f"\nLoading model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    query_embedding = model.encode([question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        matches.append(
            {
                "text": text,
                "metadata": metadata,
                "distance": distance,
            }
        )

    return matches


if __name__ == "__main__":
    question = input("Enter your question: ").strip()
    if not question:
        print("Please enter a non-empty question.")
        raise SystemExit(1)

    matches = search_documents(question, top_k=TOP_K)

    print(f"\nTop {len(matches)} results for: {question}\n")

    for rank, match in enumerate(matches, start=1):
        print(f"--- Result {rank} ---")
        print(f"Distance: {match['distance']:.4f}")
        print(f"Metadata: {match['metadata']}")
        print(f"Text: {match['text']}\n")
