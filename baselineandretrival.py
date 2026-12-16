def compare_retrieval(store, question):
    baseline = store.similarity_search_with_score(question, k=5)
    reranked = retrieve_and_rerank(store, question, 30, 5)

    print("\nBASELINE TOP 5")
    for i, (doc, score) in enumerate(baseline, 1):
        print(i, f"page={doc.metadata['page']}",
              f"vector_score={score:.3f}", doc.page_content[:90])

    print("\nRERANKED TOP 5")
    for i, (doc, score) in enumerate(reranked, 1):
        print(i, f"page={doc.metadata['page']}",
              f"cross_score={score:.3f}", doc.page_content[:90])

    return baseline, reranked