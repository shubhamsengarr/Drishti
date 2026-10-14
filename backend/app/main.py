import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api import routes_ask, routes_health, routes_upload
from .config import get_settings
from .logging_config import setup_logging

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s.log_level)
    s.data_path.mkdir(parents=True, exist_ok=True)
    if s.preload_models:
        from .cv.ocr import get_reader

        get_reader()  # load once at startup, not per request
        from .rag.embed import get_embedder
        from .rag.rerank import get_reranker

        get_embedder()
        get_reranker()
    yield


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="Drishti", version="0.1.0", lifespan=lifespan)
    # CORS wide open (CORS_ORIGINS=*) so a locally served frontend on any port can call the API
    app.add_middleware(CORSMiddleware, allow_origins=s.cors_origin_list,
                       allow_methods=["*"], allow_headers=["*"])
    app.include_router(routes_health.router)
    app.include_router(routes_upload.router)
    app.include_router(routes_ask.router)

    # Frontend: plain HTML/CSS/JS served from the same origin. Mounted LAST so the API routes above
    # (/upload, /ask, /health, ...) always win; "/" serves index.html, "/workspace.html" the workspace.
    if s.frontend_path.is_dir():
        app.mount("/", StaticFiles(directory=s.frontend_path, html=True), name="frontend")
    return app


app = create_app()
