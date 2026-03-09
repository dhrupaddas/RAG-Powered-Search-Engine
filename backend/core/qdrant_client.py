from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
from langchain_qdrant import Qdrant
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
import os

# ---------------------------------------------------
# Load environment variables
# ---------------------------------------------------

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

COLLECTION_NAME = "rag_documents_v6"
VECTOR_SIZE = 1536

# ---------------------------------------------------
# Connect to Qdrant Cloud
# ---------------------------------------------------

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

# ---------------------------------------------------
# Ensure collection exists
# ---------------------------------------------------

def ensure_collection_exists():
    try:
        qdrant_client.get_collection(COLLECTION_NAME)
        print("✅ Qdrant collection already exists")

    except Exception:
        print("⚡ Creating Qdrant collection...")

        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )

        print("✅ Collection created")


ensure_collection_exists()

# ---------------------------------------------------
# Embedding model
# ---------------------------------------------------

embeddings = OpenAIEmbeddings(
    openai_api_key=OPENAI_API_KEY
)

# ---------------------------------------------------
# LangChain Vector Store
# ---------------------------------------------------

vectorstore = Qdrant(
    client=qdrant_client,
    collection_name=COLLECTION_NAME,
    embeddings=embeddings,
)

# ---------------------------------------------------
# Functions used by other modules
# ---------------------------------------------------

def get_vectorstore():
    return vectorstore


def get_qdrant_client():
    return qdrant_client


def get_collection_name():
    return COLLECTION_NAME