from pathlib import Path
import numpy as np

from rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_INDEX_PATH,
    embed_query,
    load_index,
)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute the cosine similarity between two 1D vectors.
    Returns a float in [-1.0, 1.0], where higher means more similar.
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 3,
    min_score: float = 0.25,
    index_path: str | Path = DEFAULT_INDEX_PATH,
    model: str = DEFAULT_EMBEDDING_MODEL,
) -> list[dict]:
    """
    Embed the user's query, compare it against all stored chunk vectors
    using cosine similarity, and return the top_k most relevant chunks.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    records = load_index(index_path)
    if not records:
        return []

    query_vec = np.array(
        embed_query(cleaned_query, model=model),
        dtype=np.float32,
    )

    scored_results = []
    for record in records:
        chunk_vec = np.array(record["embedding"], dtype=np.float32)
        score = cosine_similarity(query_vec, chunk_vec)

        if score >= min_score:
            scored_results.append({
                "chunk_id": record["chunk_id"],
                "source": record["source"],
                "section": record["section"],
                "text": record["text"],
                "score": round(score, 4),
            })

    # Sort from highest similarity score to lowest
    scored_results.sort(key=lambda item: item["score"], reverse=True)

    return scored_results[:top_k]


# Quick standalone test using the assignment's sample questions
if __name__ == "__main__":
    test_queries = [
        "What is the minimum attendance requirement?",
        "What are the prerequisites for Machine Learning?",
        "How many credits is Database Systems?",
        "What is the university's scholarship policy?",
    ]

    for query in test_queries:
        print("=" * 70)
        print(f"QUERY: {query}")
        results = retrieve_relevant_chunks(query, top_k=3, min_score=0.25)

        if not results:
            print("  No relevant chunks found.")
            continue

        for rank, item in enumerate(results, start=1):
            preview = item["text"].replace("\n", " ")[:140]
            print(
                f"  {rank}. [score={item['score']:.4f}] "
                f"{item['source']} -> {item['section']}"
            )
            print(f"     {preview}...")