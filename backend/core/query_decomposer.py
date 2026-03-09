from langchain_openai import ChatOpenAI


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)


def decompose_query(question: str):

    prompt = f"""
You are a research assistant.

Break the following research question into 3 smaller sub-questions
that help answer it.

Return them as a numbered list.

Question:
{question}
"""

    response = llm.invoke(prompt)

    lines = response.content.split("\n")

    queries = []

    for line in lines:

        line = line.strip()

        if len(line) == 0:
            continue

        if line[0].isdigit():

            line = line.split(".", 1)[-1].strip()

        queries.append(line)

    queries.append(question)

    return queries