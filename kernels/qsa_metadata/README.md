# Ascend Triton QSA metadata builder

[Upstream PR #26332](https://github.com/vllm-project/vllm-ascend/pull/26332) contains the implementation and tests. This directory documents the results. The serving launcher does not install the change.

## Uniform decode

For uniform query lengths Q from 1 through 4, a token's request and position follow directly from division and remainder. The compressed layout additionally requires Q no greater than the compression ratio C. For a sequence of length S the number of compression boundaries crossed is

```text
floor(S / C) - floor((S - Q) / C) ∈ {0, 1}
```

Clamping this count to at least one gives exactly one work item per active request. This removes the need for a prefix scan and search. The fast path uses one launch per eligible metadata owner, including filling the unused slot buffer with −1. Nonuniform lengths, unsupported layouts, unknown configuration, adaptive verification and PCP retain the Torch path.

## Hardware and software

The guard tests and one-card experiments used Ascend 910B3, vllm-ascend `a26a0dabbb99`, vLLM `5ad6aec7fc14` and CANN 9.3.0.P253. Each timed call included metadata construction and device synchronization. Microbenchmark speedups apply to the builder alone.

### 1. Synchronous Builder Microbenchmark (`9,344`-slot capacity, median of 80 warm calls)

| Path | Query Len (`Q`) | Requests | Upstream Torch (µs) | Ascend Triton (µs) | Speedup |
|---|---:|---:|---:|---:|---:|
| Circular ring | 3 | 1 | 2,008.29 | 506.08 | **3.97×** |
| Circular ring | 3 | 36 | 1,963.75 | 548.02 | **3.58×** |
| Circular ring | 3 | 48 | 1,956.16 | 544.67 | **3.59×** |
| Compressed cache | 3 | 1 | 2,990.88 | 528.66 | **5.66×** |
| Compressed cache | 3 | 36 | 2,940.47 | 566.48 | **5.19×** |
| Compressed cache | 3 | 48 | 2,999.37 | 567.02 | **5.29×** |

### 2. End-to-end comparison

The two main-branch snapshots could not serve together because `KVCacheGroup.distinct_specs` was unavailable. Both serving arms therefore used the same vllm-ascend revision with vLLM v0.34.0 (`62d4bc3c7e33`). Each arm used two Ascend 910B3 NPUs with TP2, EP2 and two MTP draft tokens. Values are arithmetic means of three runs.

| Workload | Metric | Upstream Baseline | + PR `#26332` | Delta |
|---|---|---:|---:|---:|
| `64K × 1` | Steady tok/s | 89.03 | 92.18 | **+3.54%** |
| `64K × 36` | Steady tok/s | 1,357.55 | 1,364.50 | **+0.51%** |
| `21.5K × 48` | Steady tok/s | 1,845.59 | 1,889.12 | **+2.36%** |

All 53 CPU and 90 one-card NPU tests passed locally with zero skips. The local format suite passed 19 checks. Single-stream greedy output matched on 2,304 tokens and all 48 top-three probes. The mean includes the 87.09 tok/s candidate run.

Under 36-stream concurrency, exact full-sequence repeats were rare in both arms (2/108 baseline, 0/108 candidate). Metadata parity does not guarantee identical concurrent generations. These data do not measure the four-NPU routing stack.
