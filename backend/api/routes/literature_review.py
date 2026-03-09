from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
import json

from backend.core.qdrant_client import get_qdrant_client, get_collection_name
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


class ReviewRequest(BaseModel):

    topic: str
    top_k: int = 20


def retrieve_papers(topic):

    query_vector = embedding_model.embed_query(topic)

    hits = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=40,
        with_payload=True
    ).points

    docs = []

    for hit in hits:

        payload = hit.payload

        if payload is None:
            continue

        docs.append(
            {
                "content": payload["page_content"],
                "metadata": payload["metadata"],
                "score": hit.score
            }
        )

    docs = rerank_documents(topic, docs)

    return docs[:20]


@router.post("/literature-review")
def literature_review(request: ReviewRequest):

    docs = retrieve_papers(request.topic)

    papers = {}

    for doc in docs:

        source = doc["metadata"]["source"]

        if source not in papers:

            papers[source] = []

        papers[source].append(doc["content"])


    context = ""

    for paper, chunks in papers.items():

        text = " ".join(chunks[:3])

        context += f"\n\nPaper: {paper}\n{text}"


    prompt = f"""

You are an AI research assistant.

Generate a structured literature review.

Topic:
{request.topic}

Papers:
{context}

Output format:

Paper
Contribution
Method
Results

Finally include:

Research gaps
Future directions
"""


    response = llm.invoke(prompt)

    return {

        "topic": request.topic,
        "review": response.content,
        "papers_analyzed": list(papers.keys())
    }