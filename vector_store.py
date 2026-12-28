import chromadb

from chunking import PDF_PATH, create_chunks, extract_text_from_pdf
from embeddings import generate_embeddings

CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "company_documents"

if not PDF_PATH.exists():
    print(f"File not found: {PDF_PATH}")
    raise SystemExit(1)

# 1. Extract text and split it into chunks using chunking.py
full_text = extract_text_from_pdf(PDF_PATH)
chunks = create_chunks(full_text)

# 2. Generate embeddings for each chunk using embeddings.py
embeddings = generate_embeddings(chunks)

# 3. Create unique IDs and metadata for each chunk
ids = [f"{PDF_PATH.stem}_chunk_{i}" for i in range(1, len(chunks) + 1)]
metadatas = [{"filename": PDF_PATH.name} for _ in chunks]

# 4. Connect to a persistent ChromaDB database and get/create the collection
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)

# 5. Store chunks, embeddings, IDs, and metadata (upsert avoids duplicates on re-run)
collection.upsert(
    ids=ids,
    documents=chunks,
    embeddings=embeddings.tolist(),
    metadatas=metadatas,
)

# 6. Print the total number of stored chunks
print(f"\nCollection '{COLLECTION_NAME}' saved to '{CHROMA_DB_PATH}'.")
print(f"Total stored chunks: {collection.count()}")
