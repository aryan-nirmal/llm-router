# llm-router

**FastAPI gateway routing across LLMs by cost, quality, and latency — with offline semantic caching, automatic cross-model fallback, and per-request INR cost/latency logging.**

`llm-router` puts one `POST /v1/chat` interface in front of three models (`sarvam-105b`, `glm5.3-flash`, and `deepseekv4.1-flash-1017`), sends easy prompts to the cheapest good-enough route, falls back on timeouts or upstream errors, and logs token usage, latency (ms), and INR cost to SQLite with a live `/stats` JSON API and `/dashboard` view.

## Key Features

- **Rule-based routing + fallback ([`router.py`](router.py)):** Routes straightforward prompts to `sarvam-105b` and coding/debugging/analytical prompts to stronger models (`deepseekv4.1-flash-1017`, `glm5.3-flash`), failing over across the fallback chain on timeouts or provider errors (`fallback_used=true`).
- **Semantic cache ([`storage.py`](storage.py)):** Checks an exact-match SHA256 cache fast path (stripped prompt) first, then computes **offline TF-IDF cosine similarity with a `0.85` threshold** (`SEMANTIC_CACHE_THRESHOLD = 0.85`) over cached prompts with zero external embedding calls. Supports in-memory storage by default and Redis when `REDIS_URL` is set.
- **Cost & latency telemetry:** Logs every request (`model`, `routing_reason`, tokens, `latency_ms`, `cost_inr`, `cache_hit`, `fallback_used`) to SQLite (`app.db`) and serves `GET /stats` + HTML `GET /dashboard`.
- **Provider:** Built on **Sarvam Token Factory** (`https://api.sarvam.ai/v2`). The API key is read exclusively from the `SARVAM_API_KEY` environment variable and is never hardcoded or committed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set SARVAM_API_KEY=your_key_here
```

## Run the Server

```bash
uvicorn main:app --host 127.0.0.1 --port ${ROUTER_PORT:-8000}
```

Endpoints:
- `POST /v1/chat` — `{"prompt": "What is the capital of India?"}`
- `GET /stats` — JSON summary (`request_count`, `p95_latency_ms`, `total_cost_inr`, `cache_hit_rate`, `per_model_share`)
- `GET /dashboard` — HTML dashboard for the same metrics

### Using with Reprofix

[`Reprofix`](https://github.com/aryan-nirmal/reprofix) sends all Scout, Worker, and Verifier LLM requests to this server at `http://localhost:8000/v1/chat` (`--router-url http://localhost:8000/v1/chat`), keeping routing rules, retries/fallbacks, caching, and INR spend tracking in one gateway.

## Tests & Eval Harness

[`evals/run_evals.py`](evals/run_evals.py) evaluates a 50-prompt golden dataset ([`evals/golden_prompts.json`](evals/golden_prompts.json)):

```bash
pytest -v
ruff check .
python evals/run_evals.py         # offline FakeProvider (no API key required)
python evals/run_evals.py --live  # live SarvamProvider (uses SARVAM_API_KEY from .env)
```

- **Offline (`FakeProvider`):** `50/50` (`100.0%`) routing pass rate across the 50 golden prompts (`0.231 ms` avg, `0.461 ms` p95).
- **Live (`SarvamProvider`, 2026-12-15):** `50/50` HTTP `200` responses (`48/50` direct route match plus `2` automatic fallbacks `#37`/`#38` from `deepseekv4.1-flash-1017` to `glm5.3-flash`), `14/14` factual keyword checks (`answer_quality_pass`), `5,887.8 ms` avg / `30,165.3 ms` p95 latency, `₹3.001037` total live eval cost.
- **Verification log:** [`benchmarks/2026-12-15-evals.txt`](benchmarks/2026-12-15-evals.txt) (`ruff check .`, `11/11` `pytest -v`, offline eval, and live Sarvam eval).

## License

[MIT](LICENSE)
