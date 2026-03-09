from fastapi import APIRouter, UploadFile, File
from uuid import uuid4
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import tempfile

from backend.core.qdrant_client import get_qdrant_client, get_collection_name

router = APIRouter()

client = OpenAI()


# -----------------------------
# Smart Chunk Filtering
# -----------------------------
def is_valid_chunk(text: str) -> bool:

    text = text.strip()

    if len(text) < 80:
        return False

    lower = text.lower()

    blacklist = [
        "references",
        "bibliography",
        "acknowledgements",
        "copyright",
        "figure",
        "table",
        "arxiv",
        "proceedings",
        "sigir",
        "conference"
    ]

    for word in blacklist:
        if word in lower:
            return False

    if text.count("[") > 4:
        return False

    if text.count("http") > 1:
        return False

    return True


# -----------------------------
# Upload Endpoint
# -----------------------------
@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:

        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    docs = splitter.split_documents(pages)

    docs = [d for d in docs if is_valid_chunk(d.page_content)]

    document_id = str(uuid4())

    texts = [d.page_content for d in docs]

    embeddings = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts
    ).data

    vectors = [e.embedding for e in embeddings]

    payloads = []

    for doc in docs:

        payloads.append({
            "page_content": doc.page_content,
            "metadata": {
                "source": file.filename,
                "page_number": doc.metadata.get("page", 0),
                "document_id": document_id
            }
        })

    points = []

    for i, vector in enumerate(vectors):

        points.append({
            "id": str(uuid4()),
            "vector": vector,
            "payload": payloads[i]
        })

    qdrant = get_qdrant_client()

    qdrant.upsert(
        collection_name=get_collection_name(),
        points=points
    )

    return {
        "document_id": document_id,
        "filename": file.filename,
        "status": "stored_in_qdrant",
        "num_chunks_stored": len(points)
    }