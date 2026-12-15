
import os
from getpass import getpass
from langchain_groq import ChatGroq

# Enter your Groq API key securely
api_key = getpass("Enter your Groq API key: ")

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=api_key
)

def generate_multi_queries(question, n=3):
    prompt = (
        f"Generate {n} distinct search queries to retrieve "
        "relevant passages for this question. "
        "Cover synonyms, alternative phrasings, and key concepts. "
        "Return ONLY one query per line, with no numbering "
        "or extra text.\n\n"
        f"Question: {question}"
    )

    raw = llm.invoke(prompt).content.strip()

    variants = [
        line.strip("-•* 0123456789.").strip()
        for line in raw.splitlines()
        if line.strip()
    ]

    queries = [question] + [
        q for q in variants if q.lower() != question.lower()
    ]

    return list(dict.fromkeys(queries))[:n + 1]


if __name__ == "__main__":
    print("===== MULTI-QUERY GENERATION =====")

    question = input("Enter your question: ")

    if question.strip():
        queries = generate_multi_queries(question)

        print("\nGenerated Search Queries:")
        for i, query in enumerate(queries, 1):
            print(f"{i}. {query}")

        print("\nTotal Queries:", len(queries))
    else:
        print("Please enter a valid question.")
