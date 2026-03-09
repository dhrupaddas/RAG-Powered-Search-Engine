from rank_bm25 import BM25Okapi


# -----------------------------
# Query Expansion
# -----------------------------
def expand_query(query: str):

    expansions = [
        query,
        f"research paper about {query}",
        f"method proposed for {query}",
        f"problem addressed in {query}"
    ]

    return expansions


# -----------------------------
# Build BM25 Index
# -----------------------------
def build_bm25_index(docs):

    if docs is None or len(docs) == 0:
        return None

    corpus = []

    for doc in docs:

        text = doc["content"]

        tokens = text.split()

        if len(tokens) > 0:
            corpus.append(tokens)

    if len(corpus) == 0:
        return None

    bm25 = BM25Okapi(corpus)

    return bm25


# -----------------------------
# BM25 Search
# -----------------------------
def bm25_search(query, docs, top_k=10):

    if docs is None or len(docs) == 0:
        return []

    bm25 = build_bm25_index(docs)

    if bm25 is None:
        return []

    query_tokens = query.split()

    scores = bm25.get_scores(query_tokens)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []

    for doc, score in ranked[:top_k]:

        results.append(
            {
                "content": doc["content"],
                "metadata": doc["metadata"],
                "score": float(score)
            }
        )

    return results