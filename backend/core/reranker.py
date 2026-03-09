from sentence_transformers import CrossEncoder

# load reranker model
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank_documents(query, docs):

    pairs = []

    for doc in docs:
        pairs.append((query, doc["content"]))

    scores = reranker.predict(pairs)

    for i, doc in enumerate(docs):
        doc["rerank_score"] = float(scores[i])

    ranked_docs = sorted(
        docs,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return ranked_docs