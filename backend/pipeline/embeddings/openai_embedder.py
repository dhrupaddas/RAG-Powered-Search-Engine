from langchain_openai import OpenAIEmbeddings
from backend.core.config import settings


class OpenAIEmbedder:
    def __init__(self):
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set in environment.")

        self.embedder = OpenAIEmbeddings(
            model="text-embedding-3-small",  # cost-effective & strong
            api_key=settings.OPENAI_API_KEY
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embeddings for a list of text chunks.
        """
        return self.embedder.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        """
        Generate embedding for a single query.
        """
        return self.embedder.embed_query(query)