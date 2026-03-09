from langchain_community.document_loaders import UnstructuredPDFLoader
from pathlib import Path

from backend.pipeline.ingestion.chunker import chunk_documents


def load_document(file_path: Path):
    loader = UnstructuredPDFLoader(str(file_path))

    documents = loader.load()

    chunks = chunk_documents(documents)

    return chunks