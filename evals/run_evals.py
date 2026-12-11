from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import create_app
from provider import FakeProvider, SarvamProvider


def run_evals(live: bool = False) -> int:
    prompts_path = Path(__file__).resolve().parent / "golden_prompts.json"
    cases = json.loads(prompts_path.read_text(encoding="utf-8"))
    if live:
        load_dotenv(ROOT / ".env")
    provider = SarvamProvider() if live else FakeProvider()

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "eval.db"
        app = create_app(provider=provider, db_path=db_path)
        client = TestClient(app)

        passed = 0
        answer_quality_total = 0
        answer_quality_pass = 0
        answer_quality_misses: list[str] = []
        latencies: list[float] = []
        total_cost = 0.0
        failures: list[str] = []

        for case in cases:
            resp = client.post("/v1/chat", json={"prompt": case["prompt"]})
            if resp.status_code != 200:
                failures.append(f"#{case['id']} HTTP {resp.status_code}: {resp.text[:160]}")
                continue

            data = resp.json()
            latencies.append(float(data["latency_ms"]))
            total_cost += float(data["cost_inr"])

            expected_kws = case.get("expected_keywords") or []
            if expected_kws:
                answer_quality_total += 1
                resp_lower = str(data["response"]).lower()
                if any(kw.lower() in resp_lower for kw in expected_kws):
                    answer_quality_pass += 1
                else:
                    answer_quality_misses.append(
                        f"#{case['id']} expected_any={expected_kws} got={str(data['response'])[:120]!r}"
                    )

            ok = (
                bool(data["response"])
                and bool(data["routing_reason"])
                and data["model"] == case["expected_model"]
                and data["cost_inr"] >= 0
            )
            if ok:
                passed += 1
            else:
                failures.append(
                    f"#{case['id']} expected={case['expected_model']} got={data['model']} fallback={data.get('fallback_used')}"
                )

        stats = client.get("/stats").json()

    total = len(cases)
    pass_rate = (passed / total) * 100 if total else 0.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    print(f"Mode:            {'live (SarvamProvider)' if live else 'offline (FakeProvider)'}")
    print(f"Total prompts:   {total}")
    print(f"Passed:          {passed}/{total} ({pass_rate:.1f}%)")
    print(f"answer_quality_pass: {answer_quality_pass}/{answer_quality_total}")
    print(f"Average latency: {avg_latency:.3f} ms")
    print(f"p95 latency:     {stats['p95_latency_ms']:.3f} ms")
    print(f"Total cost:      ₹{total_cost:.6f}")
    print("Per-model share:")
    for model, info in stats["per_model_share"].items():
        print(f"  - {model}: {info['count']} ({info['share'] * 100:.1f}%), ₹{info['cost_inr']:.6f}")

    if live and answer_quality_misses:
        print("Answer quality misses:")
        for item in answer_quality_misses:
            print(f"  - {item}")

    if failures:
        print("Failures:")
        for item in failures:
            print(f"  - {item}")
        return 1
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Run against live SarvamProvider instead of FakeProvider.")
    args = parser.parse_args()
    raise SystemExit(run_evals(live=args.live))
