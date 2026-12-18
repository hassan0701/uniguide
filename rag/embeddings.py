import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

from rag.document_loader import load_document
from rag.chunking import chunk_sections

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_INDEX_PATH = Path("data/vector_store.json")


def get_openai_client() -> OpenAI:
    """
    Create an OpenAI client using the API key from the .env file.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY not found. Please add it to your .env file."
        )
    return OpenAI(api_key=api_key)


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 100
) -> list[list[float]]:
    """
    Convert a list of texts into embedding vectors using OpenAI's Embeddings API.
    Sends texts in batches for efficiency.
    """
    if not texts:
        return []

    client = get_openai_client()
    all_embeddings = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(
            model=model,
            input=batch
        )
        # Ensure vectors stay aligned with the original input order
        sorted_items = sorted(response.data, key=lambda item: item.index)
        all_embeddings.extend(item.embedding for item in sorted_items)

    return all_embeddings


def embed_query(
    query: str,
    model: str = DEFAULT_EMBEDDING_MODEL
) -> list[float]:
    """
    Convert a single user search query into an embedding vector.
    """
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Query cannot be empty.")

    return embed_texts([cleaned], model=model)[0]


def load_index(index_path: str | Path = DEFAULT_INDEX_PATH) -> list[dict]:
    """
    Load stored chunks and their embeddings from the local JSON vector store.
    Returns an empty list if the index does not exist yet.
    """
    path = Path(index_path)
    if not path.exists():
        return []

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    return json.loads(content)


def save_index(
    records: list[dict],
    index_path: str | Path = DEFAULT_INDEX_PATH
) -> None:
    """
    Save chunks with metadata and embeddings to a local JSON file.
    """
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def get_indexed_sources(index_path: str | Path = DEFAULT_INDEX_PATH) -> list[str]:
    """
    Return a sorted list of unique document filenames currently in the index.
    """
    records = load_index(index_path)
    return sorted({record["source"] for record in records})


def clear_index(index_path: str | Path = DEFAULT_INDEX_PATH) -> None:
    """
    Remove all stored vectors from the local index file.
    """
    save_index([], index_path)


def index_document(
    file_path: str | Path,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    model: str = DEFAULT_EMBEDDING_MODEL,
    replace_existing: bool = True
) -> dict:
    """
    Full ingestion pipeline for a single document:
    1. Extract sections (document_loader)
    2. Split into chunks with metadata (chunking)
    3. Generate embeddings
    4. Store in the local vector store (replacing duplicates if requested)
    """
    path = Path(file_path)
    sections = load_document(path)
    chunks = chunk_sections(
        sections,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:
        raise ValueError(f"No readable text was extracted from {path.name}")

    texts = [chunk["text"] for chunk in chunks]
    vectors = embed_texts(texts, model=model)

    new_records = []
    for chunk, vector in zip(chunks, vectors):
        new_records.append({
            **chunk,
            "embedding": vector
        })

    existing_records = load_index(index_path)

    if replace_existing:
        existing_records = [
            record for record in existing_records
            if record.get("source") != path.name
        ]

    updated_records = existing_records + new_records
    save_index(updated_records, index_path)

    return {
        "source": path.name,
        "sections_extracted": len(sections),
        "chunks_indexed": len(new_records),
        "total_chunks_in_store": len(updated_records),
        "embedding_dim": len(vectors[0])
    }


# Quick standalone test
if __name__ == "__main__":
    sample_path = Path("data/UniGuide_Computer_Science_Student_Guide_Sample.docx")
    summary = index_document(sample_path)

    print("Indexing completed successfully!")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    print("\nIndexed sources:", get_indexed_sources())