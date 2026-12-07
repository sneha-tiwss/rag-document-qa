"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.documents import router as documents_router
from app.core.config import get_settings
from app.vector_store.provider import VectorStoreProvider


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own the shared vector store for the application's lifetime.

    The provider opens Qdrant lazily on first use and is closed on shutdown.
    """

    provider = VectorStoreProvider()
    app.state.vector_store_provider = provider
    try:
        yield
    finally:
        provider.close()


settings = get_settings()
app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(documents_router, prefix=settings.api_prefix)
