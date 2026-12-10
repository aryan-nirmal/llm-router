from __future__ import annotations

import html
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from provider import ModelProvider, ProviderError, SarvamProvider
from router import calculate_cost_inr, fallback_chain, route_prompt
from storage import CacheBackend, RequestLogger, create_cache, prompt_cache_key

load_dotenv()


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

    @field_validator("prompt")
    @classmethod
    def prompt_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be empty or whitespace")
        return value


class ChatResponse(BaseModel):
    response: str
    model: str
    routing_reason: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_inr: float
    cache_hit: bool
    fallback_used: bool


def _render_dashboard_html(stats: dict) -> str:
    rows_html = "".join(
        f"""
        <tr>
          <th scope="row">{html.escape(model)}</th>
          <td>{info["count"]}</td>
          <td>{info["share"] * 100:.1f}%</td>
          <td>&#8377;{info["cost_inr"]:.6f}</td>
        </tr>
        """
        for model, info in stats["per_model_share"].items()
    )
    if not rows_html:
        rows_html = '<tr><td colspan="4">No requests logged yet.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LLM Router Dashboard</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #f8fafc;
      --surface: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #0f766e;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120;
        --surface: #111827;
        --text: #f8fafc;
        --muted: #94a3b8;
        --border: #1e293b;
        --accent: #2dd4bf;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    main {{
      max-inline-size: 960px;
      margin-inline: auto;
      padding: 2rem 1rem;
    }}
    header {{
      margin-block-end: 1.5rem;
    }}
    h1 {{
      margin: 0 0 0.25rem;
      font-size: 1.75rem;
    }}
    .subtitle {{
      margin: 0;
      color: var(--muted);
    }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 1rem;
      margin-block-end: 2rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1rem 1.25rem;
    }}
    .card-label {{
      font-size: 0.85rem;
      color: var(--muted);
      margin-block-end: 0.25rem;
    }}
    .card-value {{
      font-size: 1.5rem;
      font-weight: 700;
      color: var(--accent);
    }}
    .table-wrapper {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      overflow: auto;
      max-inline-size: 100%;
      container-type: inline-size;
    }}
    table {{
      inline-size: 100%;
      border-collapse: separate;
      border-spacing: 0;
      text-align: start;
      --label-1: "Model";
      --label-2: "Requests";
      --label-3: "Share";
      --label-4: "Cost (INR)";
    }}
    caption {{
      font-weight: 600;
      padding: 1rem 1.25rem 0.5rem;
      text-align: start;
    }}
    th, td {{
      padding: 0.75rem 1.25rem;
      border-block-end: 1px solid var(--border);
      white-space: nowrap;
    }}
    thead th {{
      position: sticky;
      inset-block-start: 0;
      background: var(--surface);
      color: var(--muted);
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      z-index: 1;
    }}
    tbody tr:last-child th,
    tbody tr:last-child td {{
      border-block-end: none;
    }}
    @container (width < 520px) {{
      table, thead, tbody, tr, th, td {{ display: block; }}
      thead {{ display: none; }}
      tr {{
        margin: 0.75rem;
        border: 1px solid var(--border);
        border-radius: 0.5rem;
      }}
      tbody th {{
        font-weight: 700;
        background: var(--bg);
      }}
      td:nth-child(2)::before {{ content: var(--label-2) ": "; font-weight: 600; }}
      td:nth-child(3)::before {{ content: var(--label-3) ": "; font-weight: 600; }}
      td:nth-child(4)::before {{ content: var(--label-4) ": "; font-weight: 600; }}
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>LLM Router Dashboard</h1>
      <p class="subtitle">One gateway, many models, proving the cheapest good-enough route.</p>
    </header>

    <section class="kpis" aria-label="Key metrics">
      <div class="card">
        <div class="card-label">Requests</div>
        <div class="card-value">{stats["request_count"]}</div>
      </div>
      <div class="card">
        <div class="card-label">p95 Latency</div>
        <div class="card-value">{stats["p95_latency_ms"]:.2f} ms</div>
      </div>
      <div class="card">
        <div class="card-label">Total Cost</div>
        <div class="card-value">&#8377;{stats["total_cost_inr"]:.6f}</div>
      </div>
      <div class="card">
        <div class="card-label">Cache-Hit Rate</div>
        <div class="card-value">{stats["cache_hit_rate"] * 100:.1f}%</div>
      </div>
    </section>

    <div tabindex="0" role="region" aria-labelledby="model-share-caption" class="table-wrapper">
      <table>
        <caption id="model-share-caption">Per-Model Share</caption>
        <thead>
          <tr>
            <th scope="col">Model</th>
            <th scope="col">Requests</th>
            <th scope="col">Share</th>
            <th scope="col">Cost (INR)</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>
  </main>
</body>
</html>
"""


def create_app(
    *,
    provider: ModelProvider | None = None,
    cache: CacheBackend | None = None,
    db_path: str | Path | None = None,
) -> FastAPI:
    app = FastAPI(title="llm-router", version="0.1.0")
    active_provider = provider or SarvamProvider()
    active_cache = cache or create_cache()
    active_db_path = db_path or os.environ.get("DB_PATH", "app.db")
    logger = RequestLogger(active_db_path)

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest) -> ChatResponse:
        t0 = time.perf_counter()
        key = prompt_cache_key(req.prompt)
        cached = active_cache.get(key)
        semantic_sim: float | None = None
        if cached is None:
            cached = active_cache.get_semantic(req.prompt)
            if cached is not None:
                semantic_sim = cached.get("similarity")

        if cached is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 3)
            reason = cached["routing_reason"]
            if semantic_sim is not None:
                reason = f"{reason} (semantic cache hit, sim={semantic_sim:.2f})"
            logger.log_request(
                prompt=req.prompt,
                model=cached["model"],
                routing_reason=reason,
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
                cost_inr=0.0,
                cache_hit=True,
                fallback_used=False,
            )
            return ChatResponse(
                response=cached["response"],
                model=cached["model"],
                routing_reason=reason,
                input_tokens=0,
                output_tokens=0,
                latency_ms=latency_ms,
                cost_inr=0.0,
                cache_hit=True,
                fallback_used=False,
            )

        decision = route_prompt(req.prompt)
        chain = fallback_chain(decision.model)
        errors: list[str] = []
        result = None
        fallback_used = False

        for idx, candidate_model in enumerate(chain):
            try:
                result = await active_provider.chat(candidate_model, req.prompt)
                fallback_used = idx > 0
                break
            except ProviderError as exc:
                errors.append(f"{candidate_model}: {exc}")

        if result is None:
            raise HTTPException(status_code=502, detail="; ".join(errors))

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        cost_inr = calculate_cost_inr(result.model, result.input_tokens, result.output_tokens)
        reason = decision.reason
        if fallback_used:
            reason = f"{reason} (fallback from {decision.model} to {result.model})"

        active_cache.set(
            key,
            {
                "prompt": req.prompt.strip(),
                "response": result.content,
                "model": result.model,
                "routing_reason": reason,
            },
        )
        logger.log_request(
            prompt=req.prompt,
            model=result.model,
            routing_reason=reason,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=latency_ms,
            cost_inr=cost_inr,
            cache_hit=False,
            fallback_used=fallback_used,
        )

        return ChatResponse(
            response=result.content,
            model=result.model,
            routing_reason=reason,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_ms=latency_ms,
            cost_inr=cost_inr,
            cache_hit=False,
            fallback_used=fallback_used,
        )

    @app.get("/stats")
    async def stats() -> dict:
        return logger.get_stats()

    @app.get("/dashboard", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        return HTMLResponse(content=_render_dashboard_html(logger.get_stats()))

    return app


app = create_app()
