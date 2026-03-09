from fastapi import FastAPI
from backend.api.routes import upload, query


def register_routes(app: FastAPI):
    """
    Register all API routes here.
    Every new route file must be included here.
    """

    # Upload endpoint
    app.include_router(upload.router, prefix="/api", tags=["Upload"])

    # Query endpoint (RAG search)
    app.include_router(query.router, prefix="/api", tags=["Query"])