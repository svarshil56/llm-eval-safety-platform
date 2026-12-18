"""FastAPI application entry point for AI Eval Studio."""

from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
for _candidate in (str(ROOT_DIR), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from backend.app.api.dependencies import get_api_settings, get_api_storage  # noqa: E402
from backend.app.api.routes.datasets import router as datasets_router  # noqa: E402
from backend.app.api.routes.evaluations import router as evaluations_router  # noqa: E402
from backend.app.api.routes.experiments import router as experiments_router  # noqa: E402
from backend.app.api.routes.health import router as health_router  # noqa: E402
from backend.app.api.routes.playground import router as playground_router  # noqa: E402
from backend.app.api.routes.providers import (  # noqa: E402
    legacy_models_router,
    router as providers_router,
)
from backend.app.api.routes.reports import router as reports_router  # noqa: E402
from backend.app.api.routes.safety import router as safety_router  # noqa: E402
from backend.app.schemas import ErrorResponse  # noqa: E402
from eval_platform.datasets import DatasetValidationError  # noqa: E402
from eval_platform.providers import (  # noqa: E402
    ProviderConfigError,
    ProviderError,
    ProviderHTTPError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from eval_platform.rag import DocumentLoadError  # noqa: E402
from eval_platform.safety import SafetyDatasetError  # noqa: E402
from eval_platform.storage import (  # noqa: E402
    DuplicateRecordError,
    IncompatibleComparisonError,
    RecordNotFoundError,
    ReportPathError,
    StorageError,
)

logger = logging.getLogger("eval_platform.api")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Initialize configured SQLite database schema on startup without exposing secrets."""
    settings = get_api_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level, logging.INFO))
    try:
        storage = get_api_storage()
        version = storage.initialize()
        logger.info("FastAPI startup: SQLite initialized (schema v%s).", version)
    except StorageError as exc:
        logger.warning("FastAPI startup SQLite initialization skipped: %s", exc)
    yield


def create_app() -> FastAPI:
    """Create and configure the AI Eval Studio FastAPI application."""
    app = FastAPI(
        title="AI Eval Studio API",
        version="0.1.0",
        description=(
            "FastAPI interface over the AI Eval Studio LLM Evaluation & Safety Testing Platform."
        ),
        lifespan=_lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    _register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(providers_router)
    app.include_router(legacy_models_router)
    app.include_router(playground_router)
    app.include_router(datasets_router)
    app.include_router(evaluations_router)
    app.include_router(safety_router)
    app.include_router(experiments_router)
    app.include_router(reports_router)
    return app


def _error_response(
    *,
    status_code: int,
    error: str,
    detail: str,
    request: Request,
) -> JSONResponse:
    payload = ErrorResponse(
        error=error,
        detail=detail,
        status_code=status_code,
        request_path=request.url.path,
    )
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_exc(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            status_code=422,
            error="validation_error",
            detail="; ".join(
                f"{'.'.join(str(p) for p in err.get('loc', []))}: {err.get('msg', 'invalid')}"
                for err in exc.errors()
            )
            or "Invalid request payload.",
            request=request,
        )

    @app.exception_handler(HTTPException)
    async def _http_exc(request: Request, exc: HTTPException) -> JSONResponse:
        return _error_response(
            status_code=exc.status_code,
            error="http_error",
            detail=str(exc.detail),
            request=request,
        )

    @app.exception_handler(ProviderError)
    async def _provider_exc(request: Request, exc: ProviderError) -> JSONResponse:
        if isinstance(exc, ProviderConfigError):
            code, err = 400, "provider_config_error"
        elif isinstance(exc, ProviderTimeoutError):
            code, err = 504, "provider_timeout"
        elif isinstance(exc, ProviderHTTPError):
            upstream = exc.status_code or 502
            code = upstream if upstream in {400, 401, 402, 403, 404, 408, 429} else 502
            err = "provider_http_error"
        elif isinstance(exc, ProviderResponseError):
            code, err = 502, "provider_response_error"
        else:
            code, err = 502, "provider_error"
        return _error_response(status_code=code, error=err, detail=str(exc), request=request)

    @app.exception_handler(RecordNotFoundError)
    async def _not_found_exc(request: Request, exc: RecordNotFoundError) -> JSONResponse:
        return _error_response(
            status_code=404, error="record_not_found", detail=str(exc), request=request
        )

    @app.exception_handler(FileNotFoundError)
    async def _file_not_found_exc(request: Request, exc: FileNotFoundError) -> JSONResponse:
        return _error_response(
            status_code=404, error="file_not_found", detail=str(exc), request=request
        )

    @app.exception_handler(DuplicateRecordError)
    async def _duplicate_exc(request: Request, exc: DuplicateRecordError) -> JSONResponse:
        return _error_response(
            status_code=409, error="duplicate_record", detail=str(exc), request=request
        )

    @app.exception_handler(IncompatibleComparisonError)
    async def _incompat_exc(
        request: Request, exc: IncompatibleComparisonError
    ) -> JSONResponse:
        return _error_response(
            status_code=400, error="incompatible_comparison", detail=str(exc), request=request
        )

    @app.exception_handler(ReportPathError)
    async def _report_path_exc(request: Request, exc: ReportPathError) -> JSONResponse:
        return _error_response(
            status_code=400, error="invalid_report_path", detail=str(exc), request=request
        )

    @app.exception_handler(StorageError)
    async def _storage_exc(request: Request, exc: StorageError) -> JSONResponse:
        return _error_response(
            status_code=500, error="storage_error", detail=str(exc), request=request
        )

    @app.exception_handler(DatasetValidationError)
    async def _dataset_exc(request: Request, exc: DatasetValidationError) -> JSONResponse:
        return _error_response(
            status_code=422, error="dataset_validation_error", detail=str(exc), request=request
        )

    @app.exception_handler(SafetyDatasetError)
    async def _safety_dataset_exc(request: Request, exc: SafetyDatasetError) -> JSONResponse:
        return _error_response(
            status_code=422,
            error="safety_dataset_validation_error",
            detail=str(exc),
            request=request,
        )

    @app.exception_handler(DocumentLoadError)
    async def _doc_exc(request: Request, exc: DocumentLoadError) -> JSONResponse:
        return _error_response(
            status_code=400, error="document_load_error", detail=str(exc), request=request
        )

    @app.exception_handler(ValueError)
    async def _value_exc(request: Request, exc: ValueError) -> JSONResponse:
        return _error_response(
            status_code=400, error="bad_request", detail=str(exc), request=request
        )


app = create_app()
