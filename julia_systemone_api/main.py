from __future__ import annotations

import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import os
import re
import sys
import time
from typing import Any, Callable
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import metrics
from .schemas import SystemOneRequest


LOG = logging.getLogger("julia_systemone_api")
LOG.addHandler(logging.StreamHandler(sys.stdout))
LOG.handlers[0].setFormatter(logging.Formatter("%(message)s"))
LOG.setLevel(logging.INFO)
LOG.propagate = False
MODEL_ID = "julia-1"
REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def _log(event: str, **fields: Any) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": "INFO",
        "service": "julia-systemone-api",
        "event": event,
        **fields,
    }
    LOG.info(json.dumps(record, separators=(",", ":"), ensure_ascii=False))


def _load_julia_model() -> Any:
    import torch
    from julia import load_model

    cpu_threads = int(os.environ.get("JULIA_CPU_THREADS", "4"))
    if cpu_threads < 1:
        raise ValueError("JULIA_CPU_THREADS must be at least 1")
    torch.set_num_threads(cpu_threads)
    torch.set_num_interop_threads(1)
    return load_model(
        os.environ.get("JULIA_MODEL_PATH", "/models/Julia-1"),
        device="cpu",
        strict_encoding=True,
        max_length=int(os.environ.get("JULIA_MAX_LENGTH", "8192")),
        head_length=int(os.environ.get("JULIA_HEAD_LENGTH", "512")),
    )


def _load_and_report(loader: Callable[[], Any]) -> Any:
    started = time.perf_counter()
    try:
        engine = loader()
    except Exception as exc:
        _log("model_load_failed", model=MODEL_ID, error_type=type(exc).__name__)
        raise
    _log(
        "model_load_completed",
        model=MODEL_ID,
        model_load_latency_ms=round((time.perf_counter() - started) * 1000, 3),
    )
    return engine


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "message": message,
                "type": "invalid_request_error" if status < 500 else "server_error",
                "code": code,
            }
        },
    )


def create_app(model_loader: Callable[[], Any] | None = None) -> FastAPI:
    loader = model_loader or _load_julia_model

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="julia-inference")
        application.state.inference_executor = executor
        _log("model_load_started", model=MODEL_ID)
        model_future: Future[Any] = executor.submit(_load_and_report, loader)
        application.state.model_future = model_future
        application.state.model_loaded_at = None
        try:
            yield
        finally:
            executor.shutdown(wait=True, cancel_futures=True)

    application = FastAPI(title="Julia SystemOne API", version="1.0.0", lifespan=lifespan)

    @application.get("/metrics", include_in_schema=False)
    async def metrics_endpoint():
        return metrics.response()

    @application.middleware("http")
    async def request_logging(request: Request, call_next):
        started = time.perf_counter()
        supplied_id = request.headers.get("x-request-id", "")
        request_id = supplied_id if REQUEST_ID_PATTERN.fullmatch(supplied_id) else str(uuid4())
        request.state.request_id = request_id
        request.state.model = None
        request.state.question_count = 0
        request.state.inference_latency_ms = None
        status_code = 500
        track_metrics = request.method == "POST" and request.url.path == "/v1/systemone"
        if track_metrics:
            metrics.IN_PROGRESS.inc()
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = time.perf_counter() - started
            total_ms = elapsed * 1000
            if track_metrics:
                metrics.record_request(
                    status_code, elapsed, request.state.inference_latency_ms, request.state.question_count
                )
                metrics.IN_PROGRESS.dec()
            _log(
                "request_completed",
                request_id=request_id,
                endpoint=request.url.path,
                model=request.state.model,
                question_count=request.state.question_count,
                inference_latency_ms=request.state.inference_latency_ms,
                total_latency_ms=round(total_ms, 3),
                http_status=status_code,
            )

    @application.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        message = errors[0].get("msg", "request validation failed") if errors else "request validation failed"
        return _error(422, message, "invalid_request")

    @application.get("/health/live")
    async def live():
        return {"status": "alive"}

    @application.get("/health/ready")
    async def ready(request: Request):
        future: Future[Any] | None = getattr(request.app.state, "model_future", None)
        if future is None or not future.done():
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        try:
            future.result()
        except Exception:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return {"status": "ready", "model": MODEL_ID}

    @application.post("/v1/systemone")
    async def systemone(payload: SystemOneRequest, request: Request):
        request.state.model = payload.model
        request.state.question_count = len(payload.questions)
        if payload.model != MODEL_ID:
            raise HTTPException(
                status_code=400,
                detail={"message": f"unknown model: {payload.model}", "code": "model_not_found"},
            )

        future: Future[Any] = request.app.state.model_future
        if not future.done():
            return _error(503, "Julia-1 model is not ready", "model_not_ready")
        try:
            engine = future.result()
        except Exception:
            return _error(503, "Julia-1 model failed to load", "model_not_ready")

        loop = asyncio.get_running_loop()
        inference_started = time.perf_counter()
        try:
            native_result = await loop.run_in_executor(
                request.app.state.inference_executor,
                lambda: engine.predict(state=payload.state, questions=_native_questions(payload.questions)),
            )
        except ValueError as exc:
            request.state.inference_latency_ms = round((time.perf_counter() - inference_started) * 1000, 3)
            return _error(422, str(exc), "invalid_request")
        except Exception:
            request.state.inference_latency_ms = round((time.perf_counter() - inference_started) * 1000, 3)
            _log(
                "inference_failed",
                request_id=request.state.request_id,
                model=MODEL_ID,
                error_type="inference_error",
            )
            return _error(500, "Julia-1 inference failed", "inference_error")
        request.state.inference_latency_ms = round((time.perf_counter() - inference_started) * 1000, 3)

        answers = native_result["answers"]
        _add_jev_fields(answers, payload.questions)
        return {"model": MODEL_ID, "answers": answers}

    @application.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException):
        if isinstance(exc.detail, dict):
            detail = exc.detail
        else:
            detail = {"message": str(exc.detail), "code": "invalid_request"}
        status = exc.status_code
        return JSONResponse(
            status_code=status,
            content={
                "error": {
                    "message": detail["message"],
                    "type": "server_error" if status >= 500 else "invalid_request_error",
                    "code": detail.get("code", "invalid_request"),
                }
            },
        )

    return application


def _native_questions(questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for question_id, question in questions.items():
        item: dict[str, Any] = {
            "type": question.type,
            "instructions": question.instructions,
        }
        if question.type != "noul" or question.criteria is not None:
            item["criteria"] = question.criteria
        result[question_id] = item
    return result


def _add_jev_fields(answers: dict[str, dict[str, Any]], questions: dict[str, Any]) -> None:
    for question_id, question in questions.items():
        answer = answers[question_id]
        if "max_probability" in answer:
            answer["confidence"] = answer["max_probability"]
        if question.type == "score":
            answer["legend"] = {str(index): label for index, label in enumerate(question.criteria)}


app = create_app()
