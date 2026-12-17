# Serving architecture and experiment notes

[English overview](../README.md) · [中文说明](../README_zh.md)

[v1.4 topology and GDN experiments](v1.4_topology_and_gdn.md) · [v1.5 two-card admission experiments](v1.5_sustained_wave_coalescing.md)

The measurements below come from separate experiments on Ascend 910B3 NPUs with 64 GiB HBM each. The serving stack used Qwen4-35B-A3B W4A8, TP2 with expert parallelism inside each replica, and two MTP draft tokens. One gateway distributed requests across two independent replicas. The historical version labels identify configurations in that study. They are separate from repository releases.

## Engine compatibility

The [launcher](../scripts/launch_tp2_replica.sh) is a starting point for a compatible Ascend runtime. The graph investigation used vLLM `65ada0c40` and vllm-ascend `1557e5b95` with local changes. This repository omits the full engine overlay, including draft-buffer adaptations and custom kernels. Verify the following on your build before using the example load levels.

1. Check the W4A8 checkpoint, tokenizer, chat template, MTP support, CLI flags and visible NPUs. Custom model code requires explicit `TRUST_REMOTE_CODE=1` after review. Validate one replica first. If the draft implementation assumes 36 requests, keep `MAX_NUM_SEQS=36`, use a compatible graph list and set `-max-slots-per-backend 36` on the router.
2. Check [the compilation config](../configs/compilation_v13.json) against the runtime's default split list. Explicit split lists can replace defaults. Merge the necessary GDN operators with your version's defaults, then pass the checked file with `GRAPH_CONFIG`. The example has eight prefill token buckets and 23 decode request buckets. MTP-2 can require three rows per decode request, hence 144 rows at 48 requests. The older seven-bucket prefill ladder stopped at 108 rows for its smallest decode-sized bucket.
3. `CUDAGRAPH_MODE=FULL_DECODE_ONLY` selects a simpler baseline that omits the separate capture lists. `GDN_CHECKPOINT_INTERVAL=0` omits the retention flag if unavailable. These options change the experiment. A checkpoint interval is distinct from the physical cache block size.
4. Assign each replica its own devices, local CPU cores and free ports. Per-port cache paths, temporary directories, `MASTER_PORT` and `VLLM_PORT` are set by the launcher. Check HCCL socket ranges, NUMA affinity and container isolation separately. Remove leftover launcher temporary directories only after the replica exits.
5. Compare repeated outputs, required fields, token lengths, prefix counts and memory usage before raising load. Check the engine's available KV blocks and preemption counters directly. A successful startup alone cannot establish graph correctness.

## Cache-aware routing

The [scheduler](../router/internal/scheduler/scheduler.go) works with HTTP leases. Each admitted request consumes one slot until completion or cancellation. The default admission limits compare the replica's total in-flight count with 36 for a long arrival or 48 for a shorter arrival. Saturation returns HTTP 429.

- For a flat token-ID prompt, the router hashes complete 1,152-token blocks up to 64,512 tokens. The long threshold is 32,768 IDs. An exact long prefix keeps its warm replica while capacity permits, even if a replay arrives in a different order.
- For text, the router uses a 96 KiB JSON size threshold and bounded prefix samples. Model name and cache salt participate in the digest. Text affinity tolerates up to four additional in-flight requests. Different documents with a common header can share a hint.
- The proxy learns from completed responses. For OpenAI event streams it checks the `[DONE]` sentinel. Hints expire after 30 minutes. They describe prior traffic, with no guarantee of current KV residency. Request bodies stay unchanged.
- With at least eight requests in flight and the same short-request prefix warm on two healthy replicas, the scheduler waits up to 180 ms for a partner. It first tries to reserve both slots on a single warm replica, then splits if needed. Pairs still travel as two independent HTTP requests. Set `-coalesce-window 0s` to disable pairing.

The historical gateway additionally checked exact prompt lengths, KV pressure, token budgets and health. It reserved extra slots for eligible warm traffic. The public demo uses static limits, with no backend polling. The scheduler exposes hooks for health and queue updates. Engine connections and host limits need independent supervision.

## Reusing 64K documents

The measured GDN state checkpoint interval was 64,512 tokens, equal to 56 blocks of 1,152. With the same 65,536-token prompt, restoring this checkpoint leaves 1,024 tokens to process. Both the prefix identity and the state checkpoint must survive until replay.

The v1.3 four-NPU run used 72 independent prompts, each generating 768 tokens. There were 36 requests on each replica, 2,904 KV blocks per replica, 93.01% peak KV occupancy, 98.4375% input-token reuse, zero cross-replica moves and zero preemptions.

| Warm run | Overlapping decode (output tok/s) | Wall time (s) | Whole batch (output tok/s) |
|---|---:|---:|---:|
| 1 | 2,991.03 | 24.59 | 2,249.12 |
| 2 | 2,997.75 | 24.41 | 2,265.06 |
| 3 | 2,981.45 | 24.68 | 2,240.20 |
| Mean | **2,990.08** | **24.56** | **2,251.46** |

Rates were computed before rounding times. The batch has 55,296 output tokens. Use the whole-batch rate for job planning. The larger steady figure describes the interval when all streams were generating. These experiments used different concurrency levels from single-card studies, so no fixed-workload scaling factor is inferred.

## GDN graph boundaries

In the v1.2 two-NPU experiment, the packed GDN operator consulted per-step state through the forward context. A replay with the same tensor shapes can need different state rows and prefill/decode boundaries. The tested default split list missed `vllm::qwen_gdn_packed_attention_core_norm_with_output`. Adding that one operator moved 30 GDN state operations outside replay. The main model's FX subgraph count rose from 23 to 83.

The initial JSON check went from 0/18 to 18/18 valid, followed by 90/90 across five runs. This localized the failure to the replay boundary. It did not identify a particular corrupted pointer or establish task accuracy. Later configurations retained two additional GDN variants for coverage.

Five alternating pairs on the same replica compared full decode graphs with piecewise replay disabled and enabled for mixed steps. Each injection added two documents with 18,432 cached tokens and 907 or 890 incremental tokens to 16 decoding streams.

| Median across runs | Decode graphs only | With corrected piecewise replay |
|---|---:|---:|
| Existing-stream content gap | 551.12 ms | 215.16 ms |
| New requests' mean time to first token | 649.68 ms | 312.98 ms |
| Executor step interval | 578.33 ms | 233.94 ms |
| Main-model host dispatch | 512.11 ms | 179.51 ms |

For each existing stream, the gap metric used its largest gap between content events that intersected the insertion step through 120 ms after the next step began. The run used the median across the 16 streams. Host dispatch and device execution can overlap.

## Pairing-window sweep

Each v1.2 trial kept 28 clients active for 600 seconds, then drained the outstanding work. The synthetic workload shared an 18,432-token prefix. Each window ran once.

| Window | Requests/min | P95 (s) | Unpaired timeout P99 (s) | Unpaired timeout max (s) | Paired |
|---|---:|---:|---:|---:|---:|
| 100 ms | 410.22 | 4.850 | 5.195 | 5.592 | 71.76% |
| 140 ms | 416.37 | 4.744 | 5.132 | 5.540 | 78.44% |
| **180 ms** | **424.21** | **4.671** | **5.039** | **5.270** | 84.12% |
| 200 ms | 419.61 | 4.704 | 5.065 | 5.713 | 85.24% |

At 180 ms the system completed 4,258 requests in 602.25 seconds including drain. The 200 ms window increased pairing while more pairs were split across engine steps. Single trials cannot establish a universal optimum. The two direct-dispatch controls ran for only 70 seconds each and are excluded from this table.

## Structured-output workload

In a separate v1.3 ten-minute window, up to 96 clients submitted approximately 21.5K-token inputs. The service completed 5,190 items, averaging 519.0/min with P95 14.796 s, 96.49% cached input tokens and peak replica KV occupancy of 23.91%. Three items required retries, including one HTTP 429. No preemptions occurred. A later request outside this window timed out. At full occupancy there is little headroom for probes or other clients.

The shared-prefix workload used a different template, output contract and retry policy from the synthetic window sweep. The 180 ms policy cannot be credited with the full result.

## Measurement protocol

- [Long-context client](../benchmarks/bench_64k_concurrency.py) sends distinct deterministic token-ID arrays to `/v1/completions`. Optional warmup requests generate one token each. Reusing the same seeds can leave the cache warm across invocations. For cold runs, use a fresh isolated replica. Token IDs exercise the engine without measuring text tokenization or answer quality.
- The client needs SSE, `ignore_eos`, final usage and per-chunk counts via `return_token_ids` or cumulative usage. It checks input and output lengths and the terminal event. Steady output rate counts tokens arriving from 200 ms after the latest first event through 200 ms before the earliest last event. Windows under 500 ms or incomplete batches yield `null`. This is a client-side estimate subject to stream buffering.
- Whole-batch throughput divides successful output tokens by elapsed time including drain. Per-stream TPOT excludes tokens in the initial chunk. Cached-token percentage is weighted by prompt tokens. Missing cache details yield `null`.
- Continuous chat mode sends synthetic text to `/v1/chat/completions`. Each worker starts another request after completion. HTTP 429 increases a shared pacing delay, successful responses reduce it, and failures remain in the report. Failed items are not retried. With `--json-schema` only structurally valid, completed responses contribute to throughput. A failed sample produces a nonzero exit code.
- The [mixed JSON check](../benchmarks/verify_piecewise_ablation.py) issues two staggered waves. It cannot establish that they landed in the same scheduler step. Use engine traces and matched prompts to reproduce the controlled GDN experiment.

The [QSA metadata builder results](../kernels/qsa_metadata/README.md) isolate a separate upstream change and use a separate baseline.
