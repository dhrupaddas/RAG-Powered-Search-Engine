from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict
import re

from backend.core.qdrant_client import get_qdrant_client, get_collection_name
from backend.core.bm25_retriever import expand_query, bm25_search
from backend.core.reranker import rerank_documents

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


router = APIRouter()

qdrant_client = get_qdrant_client()
COLLECTION_NAME = get_collection_name()

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


class QueryRequest(BaseModel):

    question: str
    session_id: str = "default"
    top_k: int = 6


# -------------------------------------
# Remove duplicate chunks
# -------------------------------------

def remove_duplicates(docs):

    seen = set()
    unique_docs = []

    for doc in docs:

        text = doc["content"]

        if text not in seen:

            unique_docs.append(doc)
            seen.add(text)

    return unique_docs


# -------------------------------------
# Filter chunks
# -------------------------------------

def filter_chunks(docs):

    filtered = []

    for doc in docs:

        text = doc["content"]

        if len(text) < 120:
            continue

        if "references" in text.lower():
            continue

        if re.search(r"\[\d+\]", text):
            continue

        filtered.append(doc)

    return filtered


# -------------------------------------
# Retrieve documents
# -------------------------------------

def retrieve_context(question, top_k):

    expanded_queries = expand_query(question)

    vector_results = []

    for q in expanded_queries:

        query_vector = embedding_model.embed_query(q)

        hits = qdrant_client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=30,
            with_payload=True
        ).points

        for hit in hits:

            payload = hit.payload

            if payload is None:
                continue

            vector_results.append(
                {
                    "content": payload["page_content"],
                    "metadata": payload["metadata"],
                    "score": hit.score
                }
            )

    vector_results = remove_duplicates(vector_results)

    bm25_results = []

    if len(vector_results) > 0:

        bm25_results = bm25_search(
            question,
            vector_results,
            top_k=20
        )

    merged = vector_results + bm25_results

    merged = remove_duplicates(merged)

    filtered = filter_chunks(merged)

    reranked = rerank_documents(question, filtered)

    best_docs = reranked[:top_k]

    context = ""

    sources = []

    seen_pages = set()

    for doc in best_docs:

        page = doc["metadata"]["page_number"]
        source = doc["metadata"]["source"]

        text = doc["content"]

        context += f"\n\nPage {page}:\n{text}"

        key = f"{source}-{page}"

        if key not in seen_pages:

            sources.append(
                {
                    "paper": source,
                    "page": page,
                    "preview": text[:300]
                }
            )

            seen_pages.add(key)

    return context, sources


# -------------------------------------
# Query Endpoint
# -------------------------------------

@router.post("/query")
def query(request: QueryRequest):

    context, sources = retrieve_context(
        request.question,
        request.top_k
    )

    prompt = f"""
You are an AI research assistant.

Answer using ONLY the provided context.

Rules:
- cite pages like (page X)
- do not repeat the same citation
- if not found say "I don't know"

Context:
{context}

Question:
{request.question}
"""

    response = llm.invoke(prompt)

    return JSONResponse({

        "answer": response.content,
        "sources": sources
    })