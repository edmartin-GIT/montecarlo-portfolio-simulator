"""Web server. Run locally with: uvicorn app:app --reload"""

import asyncio
import logging
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, model_validator

import market_data
import simulation

STATIC = Path(__file__).parent / "static"
MAX_RUNNING = 2
MAX_WAITING = 10

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="Monte Carlo Portfolio Simulator", docs_url=None, redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1000)
_slots = asyncio.Semaphore(MAX_RUNNING)
_waiting = 0

Ticker = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z0-9.\-^=]{1,15}$"
    ),
]


class Holding(BaseModel):
    ticker: Ticker
    weight: float = Field(ge=0, le=100, description="Percent of the portfolio")


class SimulationRequest(BaseModel):
    holdings: list[Holding] = Field(min_length=1, max_length=10)
    initial: float = Field(10_000, ge=100, le=1e12)
    days: int = Field(252, ge=21, le=1260)
    simulations: Literal[1000, 2500, 5000, 10000, 25000, 50000] = 10000
    lookback_years: int = Field(5, ge=1, le=10)
    tail_pct: int = Field(5, ge=1, le=10)

    @model_validator(mode="after")
    def weights_total_100(self):
        total = sum(h.weight for h in self.holdings)
        if abs(total - 100) > 0.11:
            raise ValueError(f"Weights must add up to 100% (now {total:g}%).")
        return self


def _simulate(req):
    holdings = [(h.ticker, h.weight) for h in req.holdings]
    try:
        prices = market_data.get_prices([t for t, _ in holdings], req.lookback_years)
    except Exception:
        log.exception("price download failed")
        raise HTTPException(502, "Yahoo Finance did not respond. Try again in a minute.")
    try:
        return simulation.run(
            prices, holdings, req.initial, req.days, req.simulations, req.tail_pct
        )
    except simulation.SimulationError as e:
        raise HTTPException(400, str(e))


@app.post("/api/simulate")
async def simulate(req: SimulationRequest):
    global _waiting
    if _waiting >= MAX_WAITING:
        raise HTTPException(429, "Too many simulations are running. Try again in a few seconds.")
    _waiting += 1
    try:
        await _slots.acquire()
    finally:
        _waiting -= 1
    try:
        return await run_in_threadpool(_simulate, req)
    finally:
        _slots.release()


@app.get("/healthz")
async def healthz():
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def headers(request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; frame-ancestors 'self' https://*.curiositylogic.com "
        "https://curiositylogic.com https://*.curiositylogic.cloud"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if not request.url.path.startswith("/static/vendor/"):
        response.headers["Cache-Control"] = "no-cache"
    return response
