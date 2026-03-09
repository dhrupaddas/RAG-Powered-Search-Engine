from pathlib import Path
from langchain_community.document_loaders import UnstructuredFileLoader


def load_document(file_path: Path):
    """
    Load document using Unstructured loader.
    Returns list of LangChain Document objects.
    """
    loader = UnstructuredFileLoader(str(file_path), mode="elements")
    documents = loader.load()
    return documents