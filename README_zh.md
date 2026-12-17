# 在昇腾 910B3 上部署 Qwen4-35B-A3B

[English](README.md) · [架构与实验明细](docs/architecture_and_results.md) · [QSA 元数据实验](kernels/qsa_metadata/README.md) · [Apache 2.0](LICENSE)

## v1.5 · 两张卡按副本合批

80 路客户端持续补单，两张卡各跑一个 TP1 副本。保持模型和推理引擎不变，只调整路由策略。合成负载下，十分钟有效吞吐从 **308.2 提高到 497.4 条/分（+61.4%）**，端到端 P95 从 **19.74 秒降至 11.70 秒（−40.7%）**。开关各测一个十分钟窗口。

![两张昇腾 910B3 在 80 路合成负载下的逐分钟有效吞吐和端到端 P95](docs/figures/wave.svg)

另一次两卡合计 42 路的固定工作量对照，按三组独立耗时合并计算，吞吐从 **340.9 提高到 499.8 条/分**。两项测试均验证了输出结构与请求编号。真实流量表现和人工标注准确率仍需独立评估。

[实验方法](docs/v1.5_sustained_wave_coalescing.md) · [Go 合批模块](router/internal/wave/wave.go) · [竞态测试](router/internal/wave/wave_test.go) · [逐请求计时数据](benchmarks/data/wave_timings.csv)

```bash
python3 benchmarks/wave_report.py
(cd router && go test -race ./...)
```

合批模块供能核实各副本缓存命中的路由器集成。下方 HTTP 示例保留原有的双请求等待策略。[v1.4 实验记录](docs/v1.4_topology_and_gdn.md) 对比四种拓扑，解释对侧停顿相差 10.14 倍的测量条件，并区分真机延迟拷贝和 CPU 环形缓冲回放。

## v1.3 · 四卡参考部署

两套独立的 vLLM 实例分别使用两张卡，组内开启 TP2 和专家并行，组间由 Go 路由器分流。长文复用时优先选择处理过同一前缀的副本。两组都处理过某个共享前缀时，路由器可以短暂等待第二条请求，再为这一对请求选组。

### 实测结果如何理解

下表来自定制引擎和网关的历史实验。**公开版提供调度算法、启动脚本、计算图配置和合成压测工具。** 完整引擎补丁、生产网关、模型权重和业务数据不随仓库发布。

| 负载 | 结果 | 统计口径 |
|---|---:|---|
| 72 份独立长文，每份输入 65,536、输出 768 token | **2,990.08 输出 token/s** | 三轮同时解码阶段的平均值，含预填充和收尾的整批平均值为 **2,251.46 token/s** |
| 16 路解码中插入两篇增量文档 | **551.12 → 215.16 ms** | 双卡受控实验中，原有请求的解码停顿 |
| 28 路共享前缀连续补单 | **424.21 条/分** | 合成负载，双篇等待窗口 180 ms，P95 为 4.671 秒 |
| 约 21.5K 输入、结构化输出、96 路客户端 | **519.0 条/分** | 另一组十分钟长测，含重试，P95 为 14.796 秒 |

1,048,576 是单请求配置上限，72 路回归使用的是 64K 输入。不同负载的输入、输出和重试策略有差异。逐轮数据和适用条件见[实验明细](docs/architecture_and_results.md)。

## 本地运行

路由器和客户端只用标准库，分别需要 Go 1.22+ 和 Python 3.10+。在仓库根目录打开独立终端启动路由器。

```bash
cd router
go test -race ./...
go build -o bin/router ./cmd/router
./bin/router -listen 127.0.0.1:8000 \
  -backends http://127.0.0.1:18001,http://127.0.0.1:18002
```

`/healthz` 只检查路由进程，`/metrics` 返回 JSON 计数。路由器转发 `GET /v1/models`、`POST /v1/completions` 和 `POST /v1/chat/completions`，请求体上限为 16 MiB。默认只监听本机。公开版未集成鉴权、租户配额、后端主动探活或引擎实时 KV 水位，建议仅在受信环境使用。

## 启动模型

准备兼容的 Linux 昇腾环境、CANN、torch-npu、vLLM、vllm-ascend 和支持 MTP 的本地 W4A8 权重。先[核对引擎版本](docs/architecture_and_results.md#engine-compatibility)，特别是分段图参数、切分名单和草稿器是否支持 48 路。分别在两个终端从仓库根目录执行以下命令，确保卡号和通信端口互不冲突。

```bash
export MODEL_PATH=/path/to/local/qwen4-w4a8
ASCEND_RT_VISIBLE_DEVICES=0,1 PORT=18001 bash scripts/launch_tp2_replica.sh
```

```bash
export MODEL_PATH=/path/to/local/qwen4-w4a8
ASCEND_RT_VISIBLE_DEVICES=2,3 PORT=18002 bash scripts/launch_tp2_replica.sh
```

启动脚本读取 [计算图 JSON](configs/compilation_v13.json)。[YAML 清单](configs/tp2_dp2_v13.yaml) 用于查阅默认值，修改清单不会改变运行参数。

## 隔离环境验证

先验证两个引擎，再测单路和交错到达的 JSON 请求。结构化检查仅验证字段和请求耗时，测量解码停顿需要额外采集时间轴。

```bash
curl -fsS http://127.0.0.1:18001/health
curl -fsS http://127.0.0.1:18002/health
curl -fsS http://127.0.0.1:8000/v1/models
python3 benchmarks/bench_64k_concurrency.py --mode long64k --warmup --concurrency 1 --max-tokens 128
python3 benchmarks/verify_piecewise_ablation.py --base-url http://127.0.0.1:18001/v1
```

逐步增加并发，观察引擎显存、抢占和输出质量。以下示例仅供已经验证容量且没有业务流量的四卡环境使用。

```bash
python3 benchmarks/bench_64k_concurrency.py --mode long64k --warmup \
  --prompt-tokens 65536 --concurrency 72 --max-tokens 768
python3 benchmarks/bench_64k_concurrency.py --mode continuous --json-schema \
  --concurrency 28 --duration-sec 600 --max-tokens 256
```

长文工具使用 vLLM 的 token ID、流式计数和强制输出长度扩展。连续补单工具使用合成文本，实际 token 数取决于分词器。缺失缓存详情时命中率显示 `null`。详见[测量方法](docs/architecture_and_results.md#measurement-protocol)。

[上游 PR #26332](https://github.com/vllm-project/vllm-ascend/pull/26332) 单独评估了 QSA 元数据优化。[双卡 A/B](kernels/qsa_metadata/README.md) 与四卡整套服务采用不同基线。引用格式见[英文说明](README.md#related-work-and-citation)。本仓库代码采用 [Apache 2.0](LICENSE)，模型权重和第三方依赖遵循各自许可。
