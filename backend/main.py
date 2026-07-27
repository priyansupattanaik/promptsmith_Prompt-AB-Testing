"""PromptSmith FastAPI backend — index, analyze, optimize, evaluate."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from analyzer import PromptAnalyzer
from evaluator import EvalEngine
from indexer import CodebaseIndexer
from optimizer import PromptOptimizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("promptsmith")

# ---------------------------------------------------------------------------
# Singleton services (cached in memory)
# ---------------------------------------------------------------------------

CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DEFAULT_REPO = os.getenv("DEFAULT_REPO_PATH", "./demo_repo")

_indexer: Optional[CodebaseIndexer] = None
_analyzer: Optional[PromptAnalyzer] = None
_optimizer: Optional[PromptOptimizer] = None
_evaluator: Optional[EvalEngine] = None


def get_indexer() -> CodebaseIndexer:
    global _indexer
    if _indexer is None:
        _indexer = CodebaseIndexer(chroma_path=CHROMA_PATH)
    return _indexer


def get_analyzer() -> PromptAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = PromptAnalyzer(indexer=get_indexer())
    return _analyzer


def get_optimizer() -> PromptOptimizer:
    global _optimizer
    if _optimizer is None:
        _optimizer = PromptOptimizer(
            indexer=get_indexer(),
            analyzer=get_analyzer(),
        )
    return _optimizer


def get_evaluator() -> EvalEngine:
    global _evaluator
    if _evaluator is None:
        _evaluator = EvalEngine()
    return _evaluator


def _resolve_repo(repo_path: str) -> str:
    """Resolve repo path relative to common mount points."""
    path = Path(repo_path)
    if path.is_dir():
        return str(path.resolve())

    # Resolve relative to CWD and common local layouts
    candidates = [
        Path.cwd() / repo_path,
        Path.cwd().parent / repo_path,
        Path.cwd().parent / "demo_repo",
        Path.cwd() / "demo_repo",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate.resolve())

    raise HTTPException(
        status_code=400,
        detail=f"Repository path not found: {repo_path}",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up indexer on startup; optionally pre-index demo_repo."""
    logger.info("PromptSmith backend starting...")
    indexer = get_indexer()
    # Best-effort pre-index of demo repo so first optimize is fast
    try:
        demo = _resolve_repo(DEFAULT_REPO)
        result = indexer.index_repository(demo)
        logger.info("Pre-indexed demo repo: %s", result)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not pre-index demo repo: %s", exc)
    yield
    logger.info("PromptSmith backend shutting down.")


app = FastAPI(
    title="PromptSmith",
    description="Context-aware prompt optimizer backed by NVIDIA NIM",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class IndexRequest(BaseModel):
    repo_path: str = Field(default="./demo_repo", description="Path to the code repository")


class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    intent: Optional[str] = None
    repo_path: str = "./demo_repo"


class OptimizeRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    intent: str = Field(default="", description="What the developer is trying to accomplish")
    repo_path: str = "./demo_repo"


class EvaluateRequest(BaseModel):
    original_prompt: str = Field(..., min_length=1)
    optimized_prompt: str = Field(..., min_length=1)
    test_input: str = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> Dict[str, Any]:
    """Health check."""
    indexer = get_indexer()
    return {
        "status": "ok",
        "service": "promptsmith",
        "chunks_in_store": indexer._collection.count(),
        "nvidia_key_set": bool(os.environ.get("NVIDIA_API_KEY")),
    }


@app.post("/index")
async def index_repo(body: IndexRequest) -> Dict[str, Any]:
    """Index a local repository into the persistent vector store."""
    repo = _resolve_repo(body.repo_path)
    try:
        result = get_indexer().index_repository(repo)
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Indexing failed")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc


@app.post("/analyze")
async def analyze_prompt(body: AnalyzeRequest) -> Dict[str, Any]:
    """Detect anti-patterns in a prompt (optionally using repo context)."""
    repo = _resolve_repo(body.repo_path)
    indexer = get_indexer()
    if not indexer.is_indexed(repo):
        try:
            indexer.index_repository(repo)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Auto-index during analyze failed: %s", exc)

    # Ensure analyzer has the live indexer
    analyzer = get_analyzer()
    analyzer.indexer = indexer
    result = analyzer.analyze(body.prompt, intent=body.intent or None)
    return result


@app.post("/optimize")
async def optimize_prompt(body: OptimizeRequest) -> Dict[str, Any]:
    """Rewrite a prompt with codebase context via NVIDIA NIM."""
    if not os.environ.get("NVIDIA_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail=(
                "NVIDIA_API_KEY is not set. "
                "Get a free key at https://build.nvidia.com and set it in .env"
            ),
        )
    repo = _resolve_repo(body.repo_path)
    try:
        # Make sure analyzer shares indexer
        opt = get_optimizer()
        opt.indexer = get_indexer()
        opt.analyzer.indexer = get_indexer()
        result = await opt.optimize(
            original_prompt=body.prompt,
            intent=body.intent or body.prompt,
            repo_path=repo,
        )
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Optimize failed")
        raise HTTPException(status_code=500, detail=f"Optimize failed: {exc}") from exc


@app.post("/evaluate")
async def evaluate_prompts(body: EvaluateRequest) -> Dict[str, Any]:
    """A/B evaluate original vs optimized prompt with a shared test input."""
    if not os.environ.get("NVIDIA_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail=(
                "NVIDIA_API_KEY is not set. "
                "Get a free key at https://build.nvidia.com and set it in .env"
            ),
        )
    try:
        result = await get_evaluator().evaluate(
            original_prompt=body.original_prompt,
            optimized_prompt=body.optimized_prompt,
            test_input=body.test_input,
        )
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Evaluate failed")
        raise HTTPException(status_code=500, detail=f"Evaluate failed: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
