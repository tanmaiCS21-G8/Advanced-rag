from qdrant_client import QdrantClient
from fastembed import TextEmbedding
from langchain_core.documents import Document
import numpy as np


print("===== MMR RETRIEVAL =====", flush=True)

client = QdrantClient(url="http://localhost:6333")

embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b) + 1e-10
    )


def mmr_retrieval(question, k=5, fetch_k=30, lambda_mult=0.5):

    print("\nGenerating question embedding...", flush=True)

    query_vector = list(
        embedding_model.query_embed(question)
    )[0].tolist()

    print("Retrieving candidate documents...", flush=True)

    response = client.query_points(
        collection_name="pdf_chunks",
        query=query_vector,
        limit=fetch_k,
        with_payload=True
    )

    points = response.points

    if not points:
        print("No documents found in Qdrant.")
        return []

    documents = [
        Document(
            page_content=(point.payload or {}).get("page_content", ""),
            metadata=(point.payload or {}).get("metadata", {})
        )
        for point in points
    ]

    print(f"Retrieved {len(documents)} candidate documents.")

    doc_vectors = np.array([
        vector.tolist()
        for vector in embedding_model.embed(
            [doc.page_content for doc in documents]
        )
    ])

    query_vector = np.array(query_vector)

    relevance = np.array([
        cosine_similarity(query_vector, vector)
        for vector in doc_vectors
    ])

    selected = []
    remaining = list(range(len(documents)))

    while remaining and len(selected) < min(k, len(documents)):

        mmr_scores = []

        for idx in remaining:

            if not selected:
                diversity_penalty = 0
            else:
                diversity_penalty = max(
                    cosine_similarity(doc_vectors[idx], doc_vectors[s])
                    for s in selected
                )

            score = (
                lambda_mult * relevance[idx]
                - (1 - lambda_mult) * diversity_penalty
            )

            mmr_scores.append((idx, score))

        best_idx = max(mmr_scores, key=lambda item: item[1])[0]

        selected.append(best_idx)
        remaining.remove(best_idx)

    return [documents[i] for i in selected]


if __name__ == "__main__":

    try:
        question = input("\nEnter your question: ").strip()

        if not question:
            print("Please enter a question.")
        else:
            mmr_docs = mmr_retrieval(
                question,
                k=5,
                fetch_k=30,
                lambda_mult=0.5
            )

            print("\n===== MMR TOP RESULTS =====")

            for i, doc in enumerate(mmr_docs, 1):
                print(f"\nRank: {i}")
                print(f"Page: {doc.metadata.get('page', 'Unknown')}")
                print("Content:", doc.page_content[:150])

            print("\nMMR Retrieval Completed!")

    except Exception as e:
        print("\nERROR:", e)
        import traceback
        traceback.print_exc()
