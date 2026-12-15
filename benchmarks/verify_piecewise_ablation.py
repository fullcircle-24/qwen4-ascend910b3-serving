#!/usr/bin/env python3
"""Staggered JSON smoke test. Reports whole-request latency and schema validity."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def _send_structured(
    base_url: str, model: str, sys_text: str, user_text: str, max_tokens: int
) -> tuple[bool, float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_text},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "mixed_ablation_probe",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string"},
                        "score": {"type": "integer"},
                        "summary": {"type": "string"},
                    },
                    "required": ["category", "score", "summary"],
                    "additionalProperties": False,
                },
            },
        },
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    elapsed = time.perf_counter() - t0
    text = data["choices"][0]["message"].get("content", "")
    try:
        obj = json.loads(text)
        valid = (
            isinstance(obj, dict)
            and isinstance(obj.get("category"), str)
            and type(obj.get("score")) is int
            and set(obj) == {"category", "score", "summary"}
            and data["choices"][0].get("finish_reason") == "stop"
            and isinstance(obj.get("summary"), str)
            and len(obj["summary"]) > 0
            and len(obj["summary"]) < 400
        )
    except Exception:
        valid = False
    return valid, elapsed


async def run_ablation(args: argparse.Namespace) -> None:
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=args.decode_streams + args.injected_prefills)
    )
    sys_text = ("Shared domain guideline block for structured analysis. " * 1200)[:24000]

    # Step 1: Warm the shared prefix once.
    warm, _ = await asyncio.to_thread(
        _send_structured, args.base_url, args.model, sys_text, "Warmup item.", args.max_tokens
    )
    if not warm:
        raise SystemExit("Invalid JSON or truncated output during warmup")

    # Step 2: Launch two waves of requests 300 ms apart.
    async def _call(idx: int, delay_s: float) -> tuple[int, bool, float]:
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        item = f"Document {idx}: " + (
            "Incremental news article content with factual details. " * 90
        )
        ok, dt = await asyncio.to_thread(
            _send_structured, args.base_url, args.model, sys_text, item, args.max_tokens
        )
        return idx, ok, dt

    tasks = [_call(i, 0.0) for i in range(args.decode_streams)]
    tasks.extend(_call(args.decode_streams + j, 0.3) for j in range(args.injected_prefills))
    results = await asyncio.gather(*tasks)

    valid_cnt = sum(1 for _, ok, _ in results if ok)
    total_cnt = len(results)
    latencies = [dt for _, _, dt in results]
    print(
        json.dumps(
            {
                "decode_streams": args.decode_streams,
                "injected_prefills": args.injected_prefills,
                "structured_valid": f"{valid_cnt}/{total_cnt}",
                "max_latency_s": round(max(latencies), 3),
                "mean_latency_s": round(sum(latencies) / len(latencies), 3),
                "sample_failures": [idx for idx, ok, _ in results if not ok][:3],
            },
            indent=2,
        )
    )
    if valid_cnt != total_cnt:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check JSON structure for two staggered request waves."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18001/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--decode-streams", type=int, default=16)
    parser.add_argument("--injected-prefills", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=200)
    args = parser.parse_args()
    if min(args.max_tokens, args.decode_streams, args.injected_prefills) < 1:
        parser.error("positive counts required")
    asyncio.run(run_ablation(args))


if __name__ == "__main__":
    main()
