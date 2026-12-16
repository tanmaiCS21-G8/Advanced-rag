
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

load_dotenv()

# 1. Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0
)

# 2. Initialize embedding model
embedding_model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Connect to Qdrant
client = QdrantClient(url="http://localhost:6333")

# 4. Load CrossEncoder model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

COLLECTION_NAME = "pdf_chunks"


# 5. Retrieve and rerank documents
def retrieve_and_rerank(question, candidate_k=30, final_k=5):

    # Convert question into embedding
    question_vector = list(
        embedding_model.embed([question])
    )[0].tolist()

    # Stage 1: Retrieve candidate documents from Qdrant
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=question_vector,
        limit=candidate_k,
        with_payload=True
    )

    candidates = []

    for point in response.points:
        payload = point.payload or {}

        doc = Document(
            page_content=payload.get("page_content", ""),
            metadata=payload.get("metadata", {})
        )

        candidates.append(doc)

    if not candidates:
        return []

    print(f"\nRetrieved {len(candidates)} candidate documents.")

    # Stage 2: CrossEncoder relevance scoring
    pairs = [
        (question, doc.page_content)
        for doc in candidates
    ]

    scores = reranker.predict(pairs)

    # Combine documents with CrossEncoder scores
    reranked = list(zip(candidates, scores))

    # Sort by highest relevance score
    reranked.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    return reranked[:final_k]


# 6. Generate final answer
def generate_answer(question, hits):

    if not hits:
        return "No relevant information found in the PDF."

    context = ""

    for i, (doc, score) in enumerate(hits, 1):
        context += (
            f"\nDocument {i}:\n"
            f"Page: {doc.metadata.get('page', 'Unknown')}\n"
            f"Content: {doc.page_content}\n"
        )

    prompt = f"""
    Answer the user's question using only the
    following retrieved PDF context.

    If the answer is not available in the context,
    clearly say that it was not found in the PDF.

    Context:
    {context}

    Question:
    {question}

    Provide a clear and accurate answer.
    """

    response = llm.invoke([("human", prompt)])

    return response.content


# 7. Main execution
if __name__ == "__main__":

    print("===== CROSS ENCODER RERANKING =====")

    question = input("\nEnter your question: ")

    hits = retrieve_and_rerank(
        question,
        candidate_k=30,
        final_k=5
    )

    print("\n===== TOP 5 RERANKED DOCUMENTS =====")

    for i, (doc, score) in enumerate(hits, 1):
        print(f"\nRank: {i}")
        print("CrossEncoder Score:", float(score))
        print("Page:", doc.metadata.get("page"))
        print("Content:", doc.page_content[:400])

    print("\n===== FINAL ANSWER =====")

    answer = generate_answer(question, hits)

    print(answer)

    print("\nCrossEncoder Completed Successfully!")