# diverge-topo

[English](README.md)

逻辑分叉诱导的多智能体协同推理。多个智能体解同一道题。答案一旦分开，系统定位第一条分叉步骤，由各组代表裁判这一步，再只把已核对的前缀和这一步送回失败的一方。通信拓扑由分叉产生，而不是事先画好。

智能体是行为主体，模型是它的端点配置。默认人口是 4 个智能体。

## 安装

需要 Python 3.11 或更高版本。

```bash
uv sync
```

安装后的命令是 `diverge-topo` 和 `diverge-topo-analyze`。

## 配置

一次运行由四份 YAML 组成。

| 部分 | 默认文件 | 作用 |
| --- | --- | --- |
| 运行参数 | `configs/base.yaml` | 随机种子、并发、重试、缓存，以及 DyTopo 与主方法选代表共用的向量接口 |
| 方法 | `configs/methods/diverge_topo.yaml` | 智能体数量、轮数上限、裁判和终局读出 |
| 模型 | `configs/models/gpt41_mini.yaml` | 单个端点，或一组端点 |
| 数据集 | `configs/datasets/math500.yaml` | JSONL 路径和答案匹配器 |

密钥放在 `api_key_env` 指定的环境变量里，不要写进 YAML。

```bash
export OPENAI_API_KEY=...
export DASHSCOPE_API_KEY=...      # DyTopo，以及 3 人及以上同组选代表
export ALIYUN_MAAS_API_KEY=...    # 混合池示例里的前三个端点
export TENCENT_MAAS_API_KEY=...   # 混合池示例里的 hy4-flash
```

### 异质智能体

仓库里的使用例是 `configs/models/heterogeneous_pool.example.yaml`。它没有密钥。复制成同目录的 `heterogeneous_pool.yaml`，把 `base_url` 换成自己的地址，再导出上面的两个密钥变量。本机那份含密钥的文件已被 Git 忽略。

`agents` 下每一块是一个端点。编号为 `i` 的智能体调用第 `i % 端点数` 个端点。没有智能体编号的调用，例如分叉定位，走第一个端点。示例里是 4 个端点，默认 4 个智能体时一一对应：

| 智能体 | 模型 | 密钥变量 |
| --- | --- | --- |
| 0 | `qwen3.7-flash` | `ALIYUN_MAAS_API_KEY` |
| 1 | `stepfun/step-3.7-flash` | `ALIYUN_MAAS_API_KEY` |
| 2 | `ZHIPU/GLM-5.3-Flash` | `ALIYUN_MAAS_API_KEY` |
| 3 | `hy4-flash` | `TENCENT_MAAS_API_KEY` |

示例里的生成上限是 128000，超时是 1200 秒。

```bash
cp configs/models/heterogeneous_pool.example.yaml configs/models/heterogeneous_pool.yaml
diverge-topo run --model configs/models/heterogeneous_pool.yaml
```

### DyTopo 的向量接口

DyTopo 和主方法共用这一文本向量。DyTopo 用它连接 query 与 key。主方法在 3 人及以上的同组里用它选代表。`configs/base.yaml` 把它指到阿里云百炼：

- 模型 `qwen3.7-text-embedding`
- `https://dashscope.aliyuncs.com/compatible-mode/v1`
- 密钥变量 `DASHSCOPE_API_KEY`
- 1024 维，每批 20 条

使用业务空间域名时，只改 `base_url`。query 与 key 的余弦不低于 0.4 才连边。

## 运行主方法

在仓库根目录执行：

```bash
# 单端点，也是命令行的默认模型
diverge-topo run

# 异质池
diverge-topo run --model configs/models/heterogeneous_pool.yaml
```

其余默认值是 `configs/methods/diverge_topo.yaml`、`configs/datasets/math500.yaml` 和 `configs/base.yaml`。常用参数：

```bash
diverge-topo run --model configs/models/heterogeneous_pool.yaml --limit 1
diverge-topo run --problem-id math-1 --problem-id math-2
diverge-topo run --no-resume          # 已完成的题也重跑
diverge-topo run --log-dir logs/pilot
```

`--resume` 默认开启。日志里已经有的题会跳过。

### 中断后续跑

进程停掉或机器重启后，用同一条命令再跑即可。`--resume` 默认开着，不必加新参数。

正式 JSONL 里已经完成的题会跳过。只有进度、还没有正式结果的题，从最后一条已写完的轮次接着跑。正在等待模型返回、还没写入进度的那一轮会重做。

失败的题记在 `logs/<run>.failures.jsonl`。它们不进入正式结果，`diverge-topo analyze` 也不会把它们当成错答。这些题不在已完成集合里，同一条命令再跑会重做。

续跑必须用同一套方法、模型、数据集筛选和种子。配置变了会拒绝启动。请换一个 `--log-dir`，或加上 `--no-resume` 重做已完成的题。

同一份日志不要开第二个进程。第二个进程会直接退出。

旁边还会有这些文件：

```text
logs/<run>.progress.jsonl
logs/<run>.failures.jsonl
logs/<run>.meta.json
```

主方法用 4 个智能体，最多 5 轮。答案按规范化形式分组，每组选出一名代表。代表对原始分叉步骤做换序盲判。失败方从已核对前缀续写。

每道完成的题都有 `stop_reason`：

| 取值 | 含义 |
| --- | --- |
| `consensus` | 全体规范化答案一致 |
| `tie` | 淘汰赛没有分出胜负 |
| `veto_stalemate` | 剩下的对阵都已被否决 |
| `max_rounds` | 达到轮数上限 |

除 `consensus` 外，`readout.mode` 记录最终答案如何选出。代表用嵌入中心度加结构规则选出；终局先看匿名裁决净胜分，再多数表决。续写拒答分 5 类，其中 3 类硬否决、2 类软撤销。

## 基线

每条基线都是一份方法配置，入口仍是 `diverge-topo run`。矩阵把方法、模型和数据集做笛卡尔积。

```bash
# 单条基线
diverge-topo run \
  --method configs/methods/mad_full.yaml \
  --model configs/models/heterogeneous_pool.yaml \
  --dataset configs/datasets/math500.yaml

# 矩阵里列出的全部方法
diverge-topo run --matrix configs/matrix.yaml
```

加上 `--matrix` 后，`--method`、`--model`、`--dataset` 被忽略。仓库里的矩阵目前只包含 `gpt41_mini` 和 MATH-500。要换模型和数据集，改 `configs/matrix.yaml` 里的 `models` 和 `datasets`。

| 方法 | 配置 | 在评测集上做什么 |
| --- | --- | --- |
| CoT | `configs/methods/cot_single.yaml` | 单智能体，温度 0，只跑一轮 |
| Self-Consistency | `configs/methods/self_consistency.yaml` | 四个独立样本，再按人数多数表决 |
| MAD | `configs/methods/mad_full.yaml` | 全连接辩论 3 轮，再多数表决 |
| Sparse-MAD | `configs/methods/sparse_mad.yaml` | 在每人度为 2 的环上辩论 |
| ReConcile | `configs/methods/reconcile.yaml` | 辩论后按自报置信度加权表决 |
| Free-MAD | `configs/methods/free_mad.yaml` | 反从众辩论，再按论文的轨迹分数结算 |
| AgentDropout | `configs/methods/agent_dropout.yaml` | 丢掉最冗余的智能体，至少保留 2 个 |
| AgentPrune | `configs/methods/agent_prune.yaml` | 只保留低秩重建后的一部分辩论边 |
| DyTopo | `configs/methods/dytopo.yaml` | query 与 key 的向量足够接近才连边 |
| diverge-topo | `configs/methods/diverge_topo.yaml` | 主方法 |

消融在 `configs/methods/ablations/`。它们仍是 `diverge_topo`，各自关掉或打开一项：分组、截断、隐藏组大小、隐藏答案、换序、后缀屏蔽、回滚。把对应 YAML 传给 `--method` 即可。

`configs/sensitivity/agents_4.yaml` 把主方法固定为 4 个智能体。方法默认值现在已经是 4。

## 评测集

MATH-500、AIME、LogiQA 2.0 和 GPQA Diamond 仍然指向 `data/samples/` 里的占位题。这四项在论文实验前把 `path` 改成你的 JSONL。下面三个新基准已经是抽好的切片，放在 `data/benchmarks/`。筛选在加载时生效，把 `path` 指到全量文件后，抽出的仍是同一批题。

| 数据集 | 配置 | 匹配器 | 实际加载 |
| --- | --- | --- | --- |
| MATH-500 | `configs/datasets/math500.yaml` | SymPy | level 4 和 5 中按种子 42 抽 100 题 |
| AIME 2024–2025 | `configs/datasets/aime_24_25.yaml` | SymPy | 文件中的全部题目 |
| LogiQA 2.0 | `configs/datasets/logiqa2.yaml` | 选择题 | 按种子 42 抽 100 题 |
| GPQA Diamond | `configs/datasets/gpqa_diamond.yaml` | 选择题 | 按种子 42 抽 100 题 |
| SmallMath | `configs/datasets/smallmath.yaml` | SymPy | level 6 的全部 100 题 |
| Omni-MATH-Rule | `configs/datasets/omni_math_rule.yaml` | 规则判分 | 难度 7 到 10，再按种子 42 抽 100 题 |
| Pencil Puzzle Bench | `configs/datasets/pencil_puzzle.yaml` | 走子重放 | 20 种谜题各抽 5 道，种子 42 |

MATH-500 从题目的 `level` 或 `metadata.level` 读取难度。整数 `4` 和 `"Level 4"` 都算。没有难度字段的题会被丢掉。留下的 level 4 和 5 再抽到 100 题。

LogiQA 2.0、GPQA Diamond 和 MATH-500 的抽样都是无放回的。先按题号排序，再用 `sample_seed` 打乱，取前 `sample_size` 题。同一份文件、同一个种子，抽出的 100 题不变。过滤后不足 100 题时全部保留。现在的占位文件就是这种情况，所以试跑仍会看到其中每一道符合条件的题。

```yaml
levels: [4, 5]       # MATH-500，先过滤再抽样
sample_size: 100
sample_seed: 42
```

JSONL 每行一个对象，例如：

```json
{"id": "math-1", "question": "What is 1 + 1?", "answer": "2", "level": 4}
```

SmallMath 是 MathArena 的 level 6（许可证 CC BY-NC-SA 4.0）。这一档本来就是 100 题，所以抽样后仍是整档。Omni-MATH-Rule 的 T4 取难度闭区间 7 到 10，再按种子 42 抽 100 题。它的判分器是 Qwen2.5-Math / Omni-MATH-Rule 的 `math_equal`：字符串、数值误差、元组、矩阵和 SymPy。MATH-500 和 AIME 仍用原来的 SymPy 判分。

Pencil Puzzle Bench 从 Golden 300 里按 20 个类型各抽 5 道。存下来的答案是 puzz.link 链接。模型要给出 JSON 走子列表。判分用 `ppbench.Puzzle.isComplete()` 重放，不和官方走法字符串比较。两套不同走法只要都能完成棋盘，就记成同一个答案。跑这个基准前安装 Node.js 和判分器：

```bash
uv pip install --python .venv/bin/python \
  "ppbench @ git+https://github.com/approximatelabs/pencil-puzzle-bench"
```

三个切片可以用 `.venv/bin/python scripts/prepare_benchmarks.py` 重新生成。完整下载留在 `data/official/`，不提交。

也可以使用 `problem_id` / `uid`、`problem` / `prompt`、`gold` / `gold_answer` / `target`。其余字段会保留为元数据。`configs/matrix.yaml` 目前只列入了 MATH-500。要跑其余评测集，把对应的数据集 YAML 加到 `datasets` 下面。

## 产出

完成的题目追加写入一个 JSONL 文件：

```text
logs/<数据集>__<模型名>__<方法名>__<消融名>.jsonl
```

异质池上的主方法对应：

```text
logs/math500__heterogeneous_pool__diverge_topo__main.jsonl
```

每一行是 `{"schema_version": 1, "episode": ...}`。其中有最终答案、对错、`stop_reason`、词元账本，以及每轮的意见组、通信边、裁判结果和轨迹。运行中抛错的题写入 `logs/<run>.failures.jsonl`，不写入这个文件，终端会打印失败题号。未完成的轮次在 `logs/<run>.progress.jsonl`，这次运行的配置指纹在 `logs/<run>.meta.json`。

日志旁边还有两处缓存。`.cache/llm/` 保存温度为 0 的调用。`.cache/rollouts/` 保存可跨方法复用的首轮轨迹。

汇总表需要再跑一次：

```bash
diverge-topo analyze logs/math500__heterogeneous_pool__diverge_topo__main.jsonl
```

结果写到 `analysis_out/summary.csv`、`summary.tex`、`pareto_points.csv` 和 `ablation_bars.csv`。`diverge-topo-analyze` 是同一个导出命令。

## 测试

```bash
uv run pytest
```
