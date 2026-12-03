"""Liveness and readiness (section 4.3, 4.4)."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

router = APIRouter()


@router.get("/healthz")
def healthz() -> dict[str, str]:
    """Is the process alive? Must never touch Chroma, Redis or the LLM."""
    return {"status": "alive"}


@router.get("/readyz")
def readyz(request: Request, response: Response) -> dict[str, object]:
    """Ready only when Chroma, the pinned collection, and Redis (if enabled) are healthy."""
    settings = request.app.state.settings
    checks: dict[str, str] = {}
    ok = True

    if settings.retriever == "chroma":
        retriever = request.app.state.retriever
        try:
            info = retriever.collection_info()
            if info["count"] < 1:
                checks["chroma"] = f"empty collection '{settings.collection}'"
                ok = False
            elif info["embed_model"] and info["embed_model"] != settings.embed_model:
                checks["chroma"] = (
                    f"embed_model mismatch: collection has {info['embed_model']!r}, "
                    f"config has {settings.embed_model!r}"
                )
                ok = False
            else:
                checks["chroma"] = f"ok (chunks={info['count']}, embed_model={info['embed_model']})"
        except Exception as exc:
            checks["chroma"] = f"unreachable: {type(exc).__name__}: {exc}"
            ok = False
    else:
        checks["retriever"] = f"stub ({settings.retriever})"

    if settings.cache_enabled and settings.redis_host and settings.retriever == "chroma":
        cache = getattr(request.app.state, "cache", None)
        if cache is not None and cache.ping_redis():
            checks["redis"] = "ok"
        else:
            checks["redis"] = f"unreachable ({settings.redis_host}:{settings.redis_port})"
            ok = False

    if not ok:
        response.status_code = 503
        return {"status": "not_ready", "checks": checks}
    return {"status": "ready", "checks": checks}
