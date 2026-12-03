"""FastAPI app: minimal single-page UI + JSON endpoints.

Endpoints
---------
GET  /               the UI (static/index.html)
GET  /api/health     mode + model + sample size (no secrets)
GET  /api/personas   bundled sample summary + provenance
POST /api/interview  {"product": {...} | null, "n": 20, "seed": 7}
                     -> full interview result (all four outputs)

In demo mode the app works with no keys and no network. In live mode
(VCR_MODE=live) POST /api/interview needs ANTHROPIC_API_KEY and
returns 400 without it.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.config import DEMO_PRODUCT, Product, Settings
from app.interview import run_interview
from app.personas import load_bundled_sample, load_provenance

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ProductIn(BaseModel):
    name: str | None = None
    description: str | None = None
    price_krw: int | None = None
    target: str | None = None
    ad_copy_a: str | None = None
    ad_copy_b: str | None = None


class InterviewIn(BaseModel):
    product: ProductIn | None = None
    n: int = 20
    seed: int = 7


def _product_from(body: InterviewIn) -> Product:
    base = DEMO_PRODUCT
    if body.product is None:
        return base
    p = body.product
    return Product(
        name=p.name or base.name,
        description=p.description or base.description,
        price_krw=p.price_krw if p.price_krw is not None else base.price_krw,
        price_label=f"월 {p.price_krw:,}원"
        if p.price_krw is not None
        else base.price_label,
        servings=base.servings,
        frequency=base.frequency,
        target=p.target or base.target,
        fictional=True,
        ad_copy_a=p.ad_copy_a or base.ad_copy_a,
        ad_copy_b=p.ad_copy_b or base.ad_copy_b,
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title="Virtual Customer Research — Nemotron Personas Korea")

    @app.get("/api/health")
    def health():
        return {"status": "ok", **settings.describe()}

    @app.get("/api/personas")
    def personas():
        bundled = load_bundled_sample(settings.data_file)
        return {
            "bundled_sample_n": len(bundled),
            "provenance": load_provenance(settings.data_file),
            "personas": [p.to_dict() for p in bundled],
        }

    @app.post("/api/interview")
    def interview(body: InterviewIn):
        if body.n < 1 or body.n > 100:
            raise HTTPException(status_code=400, detail="n must be 1..100")
        if settings.mode == "live" and not settings.llm_configured:
            raise HTTPException(
                status_code=400,
                detail="Live mode needs ANTHROPIC_API_KEY (see .env.example).",
            )
        try:
            return run_interview(settings, _product_from(body), body.n, body.seed)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
