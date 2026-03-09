from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Import Routes
from backend.api.routes import upload
from backend.api.routes import query
from backend.api.routes import literature_review


# ------------------------------------
# FastAPI App
# ------------------------------------

app = FastAPI(
    title="AI Research Assistant",
    description="RAG-based research assistant for analyzing research papers",
    version="1.0.0"
)


# ------------------------------------
# CORS Configuration
# ------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------
# Register Routes
# ------------------------------------

app.include_router(upload.router)
app.include_router(query.router)
app.include_router(literature_review.router)


# ------------------------------------
# Root Endpoint
# ------------------------------------

@app.get("/")
def root():

    return {
        "message": "AI Research Assistant API Running",
        "status": "healthy"
    }


# ------------------------------------
# Health Check Endpoint
# ------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok"
    }