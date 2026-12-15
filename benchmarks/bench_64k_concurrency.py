#!/usr/bin/env python3
"""Synthetic token-ID decode benchmark and continuous shared-prefix chat soak."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field


@dataclass
class Sample:
    elapsed: float = 0
    prompt: int = 0
    cached: int | None = None
    output: int = 0
    error: str = ""
    # Arrival time and cumulative generated tokens after each nonempty chunk.
    events: list[tuple[float, int]] = field(default_factory=list)
    ttft: float = 0


def percentile(values, pct):
    return round(sorted(values)[math.ceil(len(values) * pct / 100) - 1], 4) if values else None


def summarize(samples, wall):
    valid = [s for s in samples if not s.error]
    latencies = [s.elapsed for s in valid]
    inputs = sum(s.prompt for s in valid)
    cache = None
    if inputs and all(s.cached is not None for s in valid):
        cache = round(100 * sum(s.cached for s in valid) / inputs, 2)
    return {
        "succeeded": len(valid),
        "failed": len(samples) - len(valid),
        "errors": dict(Counter(s.error for s in samples if s.error)),
        "wall_sec": round(wall, 3),
        "wall_output_tok_s": round(sum(s.output for s in valid) / wall, 2),
        "prefix_cache_hit_pct": cache,
        "p50_latency_s": percentile(latencies, 50),
        "p95_latency_s": percentile(latencies, 95),
        "p99_latency_s": percentile(latencies, 99),
        "max_latency_s": percentile(latencies, 100),
    }


def read_stream(response, start, args, expected):
    events = []
    count = 0
    usage = {}
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        frame = raw[5:].strip()
        if frame == b"[DONE]":
            # Drain the HTTP trailer before closing the client connection.
            while response.read(65536):
                pass
            break
        data = json.loads(frame)
        if "error" in data:
            return Sample(error="stream_error")
        usage = data.get("usage") or usage
        choices = data.get("choices") or []
        if choices:
            delta = len(choices[0].get("token_ids") or [])
            cumulative = (data.get("usage") or {}).get("completion_tokens")
            if not delta and cumulative is None and choices[0].get("text"):
                return Sample(error="missing_stream_counts")
            count = count + delta if delta else max(count, cumulative or 0)
            if count and (not events or count > events[-1][1]):
                events.append((time.perf_counter(), count))
    else:
        return Sample(error="missing_done")
    if not events or count != expected or usage.get("completion_tokens") != expected:
        return Sample(error="incomplete_output")
    if usage.get("prompt_tokens") != args.prompt_tokens:
        return Sample(error="prompt_length_mismatch")
    return Sample(
        time.perf_counter() - start,
        args.prompt_tokens,
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        count,
        events=events,
        ttft=events[0][0] - start,
    )


def post(args, body, expected=0):
    endpoint = "/completions" if expected else "/chat/completions"
    request = urllib.request.Request(
        args.base_url.rstrip("/") + endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=args.timeout_sec) as response:
            if expected:
                return read_stream(response, start, args, expected)
            data = json.load(response)
        usage = data.get("usage") or {}
        choice = data["choices"][0]
        if choice.get("finish_reason") != "stop":
            return Sample(error="unfinished")
        content = choice["message"]["content"]
        if not content:
            return Sample(error="empty_output")
        if args.json_schema:
            parsed = json.loads(content)
            if (
                not isinstance(parsed, dict)
                or set(parsed) != {"relevant", "score", "reason"}
                or not (
                    isinstance(parsed["relevant"], bool)
                    and type(parsed["score"]) is int
                    and isinstance(parsed["reason"], str)
                )
            ):
                return Sample(error="invalid_schema")
        return Sample(
            time.perf_counter() - start,
            int(usage.get("prompt_tokens", 0)),
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            int(usage.get("completion_tokens", 0)),
        )
    except urllib.error.HTTPError as exc:
        exc.close()
        return Sample(error=f"HTTP_{exc.code}")
    except Exception as exc:
        # Keep response bodies, request URLs and document text out of logs.
        return Sample(error=type(exc).__name__)


def decode_stats(samples):
    stats = {
        "steady_output_tok_s": None,
        "overlap_sec": None,
        "p50_ttft_s": None,
        "p50_tpot_ms": None,
    }
    if any(s.error for s in samples):
        return stats
    stats["p50_ttft_s"] = percentile([s.ttft for s in samples], 50)
    tpots = []
    for s in samples:
        first, last = s.events[0], s.events[-1]
        if last[1] > first[1]:
            tpots.append(1000 * (last[0] - first[0]) / (last[1] - first[1]))
    stats["p50_tpot_ms"] = percentile(tpots, 50)
    lo = max(s.events[0][0] for s in samples) + 0.2
    hi = min(s.events[-1][0] for s in samples) - 0.2
    if hi - lo >= 0.5:
        total = 0
        for s in samples:
            prev = 0
            for stamp, count in s.events:
                if lo < stamp <= hi:
                    total += count - prev
                prev = count
        stats["steady_output_tok_s"] = round(total / (hi - lo), 2)
        stats["overlap_sec"] = round(hi - lo, 3)
    return stats


async def run_long(args):
    # Separate CPU-side generation and serialization from the timed wave.
    prompts = [
        json.dumps(
            random.Random(i).choices(range(1000, 9000), k=args.prompt_tokens), separators=(",", ":")
        ).encode()
        for i in range(args.concurrency)
    ]

    async def wave(length):
        common = json.dumps(
            dict(
                model=args.model,
                temperature=0,
                max_tokens=length,
                ignore_eos=True,
                stream=True,
                return_token_ids=True,
                stream_options=dict(include_usage=True, continuous_usage_stats=True),
            )
        ).encode()
        bodies = [common[:-1] + b',"prompt":' + prompt + b"}" for prompt in prompts]
        start = time.perf_counter()
        results = await asyncio.gather(
            *(asyncio.to_thread(post, args, body, length) for body in bodies)
        )
        return results, time.perf_counter() - start

    if args.warmup:
        pre, seconds = await wave(1)
        if any(s.error for s in pre):
            return {"phase": "warmup", **summarize(pre, seconds)}
    results, seconds = await wave(args.max_tokens)
    return {
        "phase": "measurement",
        "warmup": args.warmup,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        **summarize(results, seconds),
        **decode_stats(results),
    }


async def run_continuous(args):
    prefix = (
        "Classify the next record. Return relevant, score (0 to 100) and reason. "
        + "case7 " * args.shared_prefix_words
    )
    props = {
        "relevant": {"type": "boolean"},
        "score": {"type": "integer"},
        "reason": {"type": "string"},
    }
    schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
    payload = dict(model=args.model, temperature=0, max_tokens=args.max_tokens, stream=False)
    if args.json_schema:
        payload["response_format"] = dict(
            type="json_schema", json_schema=dict(name="record", strict=True, schema=schema)
        )
    results = []
    sequence = 0
    delay = 0.0
    start = time.perf_counter()
    deadline = start + args.duration_sec

    async def worker():
        nonlocal sequence, delay
        while time.perf_counter() < deadline:
            if delay:
                await asyncio.sleep(delay)
            if time.perf_counter() >= deadline:
                break
            sequence += 1
            record = f"Record {sequence}. " + f"sample{sequence % 32} " * args.item_words
            body = json.dumps(
                dict(
                    payload,
                    messages=[
                        dict(role="system", content=prefix),
                        dict(role="user", content=record),
                    ],
                )
            ).encode()
            result = await asyncio.to_thread(post, args, body)
            results.append(result)
            if result.error == "HTTP_429":
                delay = min(1.0, max(0.05, delay * 2))
            elif not result.error:
                delay = max(0.0, delay * 0.8 - 0.01)
            else:
                await asyncio.sleep(0.1)

    await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    elapsed = time.perf_counter() - start
    stats = summarize(results, elapsed)
    stats["req_per_min"] = round(60 * stats["succeeded"] / elapsed, 2)
    stats["json_schema"] = args.json_schema
    return stats


async def run(args):
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=args.concurrency)
    )
    report = await (run_long(args) if args.mode == "long64k" else run_continuous(args))
    print(json.dumps({"mode": args.mode, "concurrency": args.concurrency, **report}, indent=2))
    return int(bool(report["failed"] or not report["succeeded"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--mode", choices=["long64k", "continuous"], required=True)
    parser.add_argument("--concurrency", type=int, default=28)
    parser.add_argument("--max-tokens", type=int, default=134)
    parser.add_argument("--duration-sec", type=int, default=60)
    parser.add_argument("--prompt-tokens", type=int, default=65536)
    parser.add_argument("--shared-prefix-words", type=int, default=9216)
    parser.add_argument("--item-words", type=int, default=450)
    parser.add_argument("--json-schema", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--timeout-sec", type=float, default=600)
    args = parser.parse_args()
    if (
        min(
            args.concurrency,
            args.max_tokens,
            args.duration_sec,
            args.prompt_tokens,
            args.timeout_sec,
            args.shared_prefix_words,
            args.item_words,
        )
        <= 0
    ):
        parser.error("all numeric settings must be positive")
    if (args.json_schema and args.mode != "continuous") or (args.warmup and args.mode != "long64k"):
        parser.error("--json-schema is for continuous mode and --warmup is for long64k")
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
