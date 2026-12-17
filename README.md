# Qwen4-35B-A3B serving on Ascend 910B3

[中文说明](README_zh.md) · [Architecture and results](docs/architecture_and_results.md) · [QSA metadata experiments](kernels/qsa_metadata/README.md) · [Apache 2.0](LICENSE)

## v1.5 · Grouping warm requests on two NPUs

With 80 clients continuously replacing completed requests, a router change raised synthetic throughput from **308.2 to 497.4 valid responses/min** (+61.4%) and cut P95 from **19.74 to 11.70 s** (−40.7%). Each policy ran for one measured ten-minute window on two independent TP1 replicas. The model and inference engine stayed the same.

![Valid completions per minute and end-to-end P95 for 80 clients on two Ascend NPUs](docs/figures/wave.svg)

At 42 total clients, three fixed-work synthetic profiles yielded **340.9 → 499.8 valid/min** pooled across separate runs. These tests check response structure and request identity. Live throughput and human-graded accuracy remain separate questions.

[Measurement protocol](docs/v1.5_sustained_wave_coalescing.md) · [Go admission gate](router/internal/wave/wave.go) · [Race tests](router/internal/wave/wave_test.go) · [Timing data](benchmarks/data/wave_timings.csv)

```bash
python3 benchmarks/wave_report.py
(cd router && go test -race ./...)
```

The gate is an optional library for routers with verified per-replica token estimates. The HTTP command below keeps the original pairing policy. The [v1.4 study](docs/v1.4_topology_and_gdn.md) compares four layouts, examines a 10.14× difference in opposite-group stalls and separates device-copy tests from CPU ring-buffer replay.

## v1.3 · Four-card reference deployment

A reference implementation for serving a W4A8 mixture-of-experts model on Atlas A2. Two independent vLLM replicas each use two NPUs with tensor and expert parallelism. A Go reverse proxy routes repeated documents back to a warm replica and can dispatch pairs of requests that share a prefix.

```text
                              ┌─ replica A   TP2 + EP2   NPU 0,1
OpenAI client ── Go router ───┤
                              └─ replica B   TP2 + EP2   NPU 2,3
```

### What we measured

The experiments used a customized engine and gateway. **These are historical results.** This repository contains the routing algorithm, a launcher, graph settings and synthetic clients. The complete engine patches, model weights, production gateway and evaluation data are outside this release.

| Workload | Result | How to read it |
|---|---:|---|
| 72 independent 65,536-token prompts, 768 output tokens each | **2,990.08 output tok/s** | Three-run mean during overlapping decode. Whole-batch mean was **2,251.46 tok/s** including prefill and drain. |
| 16 decoding streams plus two incremental prefills | **551.12 → 215.16 ms** | Stall on existing streams in a controlled two-NPU graph experiment. |
| 28 clients continuously replacing completed requests | **424.21 requests/min** | Shared-prefix synthetic workload. P95 was 4.671 s with a 180 ms pairing window. |
| 96 clients, approximately 21.5K input tokens and structured output | **519.0 requests/min** | Separate ten-minute workload with retries. P95 was 14.796 s. |

The **1,048,576** context setting is a per-request configuration limit. The 72-stream test used 64K prompts. The [experiment notes](docs/architecture_and_results.md) include run-level timings, graph boundaries, capacity limits and a window sweep.

## Run the router locally

Go 1.22+ and Python 3.10+ are sufficient for the proxy and clients. They use only their standard libraries. From the repository root, run the following in a dedicated terminal.

```bash
cd router
go test -race ./...
go build -o bin/router ./cmd/router
./bin/router -listen 127.0.0.1:8000 \
  -backends http://127.0.0.1:18001,http://127.0.0.1:18002
```

`GET /healthz` checks the proxy process. `GET /metrics` returns JSON counters. The proxy forwards `GET /v1/models`, `POST /v1/completions` and `POST /v1/chat/completions`. Requests are limited to 16 MiB. The default listener is loopback-only. Keep this reference proxy on a trusted host. It has no client authentication, automatic backend health polling, tenant quotas or live KV capacity checks.

## Bring up two replicas

Use a compatible Linux Ascend environment with CANN, torch-npu, vLLM, vllm-ascend, a local W4A8 checkpoint and MTP support. Check the [version and graph requirements](docs/architecture_and_results.md#engine-compatibility) first. The reference launcher assumes support for separate decode and prefill capture lists and a 48-request draft buffer.

Run each command in its own terminal from the repository root. Set `MODEL_PATH` in both shells. Use separate device pairs and non-overlapping communication ports.

```bash
export MODEL_PATH=/path/to/local/qwen4-w4a8
ASCEND_RT_VISIBLE_DEVICES=0,1 PORT=18001 bash scripts/launch_tp2_replica.sh
```

```bash
export MODEL_PATH=/path/to/local/qwen4-w4a8
ASCEND_RT_VISIBLE_DEVICES=2,3 PORT=18002 bash scripts/launch_tp2_replica.sh
```

The launcher reads [compilation_v13.json](configs/compilation_v13.json). The [YAML manifest](configs/tp2_dp2_v13.yaml) summarizes defaults for readers. It is not parsed by the launcher or proxy. Verify both engines directly before routing any load.

```bash
curl -fsS http://127.0.0.1:18001/health
curl -fsS http://127.0.0.1:18002/health
curl -fsS http://127.0.0.1:8000/v1/models
```

## Benchmark an isolated deployment

Start with a single request. Check actual engine cache usage, preemptions and output quality before increasing concurrency. The mixed JSON check sends two waves 300 ms apart to a replica. It checks response structure and request latency. Device traces are needed for actual decode-stall attribution.

```bash
python3 benchmarks/bench_64k_concurrency.py --mode long64k --warmup --concurrency 1 --max-tokens 128
python3 benchmarks/verify_piecewise_ablation.py --base-url http://127.0.0.1:18001/v1
```

On a validated, idle four-card deployment, the larger examples are

```bash
python3 benchmarks/bench_64k_concurrency.py --mode long64k --warmup \
  --prompt-tokens 65536 --concurrency 72 --max-tokens 768
python3 benchmarks/bench_64k_concurrency.py --mode continuous --json-schema \
  --concurrency 28 --duration-sec 600 --max-tokens 256
```

The long test uses vLLM extensions for prompt IDs, streaming token counts and EOS control. The chat test uses synthetic text with tokenizer-dependent lengths. [Read the measurement definitions](docs/architecture_and_results.md#measurement-protocol) before comparing runs.

## Related work and citation

[Upstream contribution #26332](https://github.com/vllm-project/vllm-ascend/pull/26332) covers a separate Triton optimization for QSA metadata. Its [A/B results](kernels/qsa_metadata/README.md) isolate that change on a different software baseline.

```bibtex
@misc{qwen4ascend910b3serving,
  author = {{fullcircle-24}},
  title = {{Qwen4-35B-A3B} Serving on Four {Ascend 910B3} NPUs},
  year = {2026},
  url = {https://github.com/fullcircle-24/qwen4-ascend910b3-serving}
}
```

The code is distributed under the [Apache License 2.0](LICENSE). Model weights and third-party dependencies retain their respective licenses.
