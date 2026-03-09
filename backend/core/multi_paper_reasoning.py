from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

def summarize_papers(question, docs):

    papers = {}

    for doc in docs:
        source = doc["metadata"]["source"]

        if source not in papers:
            papers[source] = []

        papers[source].append(doc["content"])

    summaries = []

    for source, chunks in papers.items():

        context = "\n".join(chunks[:5])

        prompt = f"""
You are analyzing a research paper.

Extract the key contribution relevant to this question.

Question:
{question}

Paper Content:
{context}

Return a concise summary.
"""

        response = llm.invoke([
            HumanMessage(content=prompt)
        ])

        summaries.append(
            {
                "source": source,
                "summary": response.content
            }
        )

    return summaries