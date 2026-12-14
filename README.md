# diverge-topo

[中文](README.zh-CN.md)

Logic-divergence topology for multi-agent reasoning. Several agents solve the same problem. When their answers split, the system finds the first divergent step, has the representatives judge that step, and sends only the verified prefix plus that step back to the losing side. The collaboration graph is induced by the divergence, not drawn in advance.

An agent is the actor. A model is that agent's endpoint. The default population is 4 agents.

## Install

Python 3.11 or newer.

```bash
uv sync
```

The console commands are `diverge-topo` and `diverge-topo-analyze`.

## Configuration

A run is four YAML files.

| Piece | Default | Role |
| --- | --- | --- |
| Runtime | `configs/base.yaml` | Seed, concurrency, retries, caches, and the embedding endpoint shared by DyTopo and representative election |
| Method | `configs/methods/diverge_topo.yaml` | Agent count, round limit, judge, and readout |
| Model | `configs/models/gpt41_mini.yaml` | One endpoint, or a list of endpoints |
| Dataset | `configs/datasets/math500.yaml` | JSONL path and answer matcher |

Put API keys in environment variables named by `api_key_env`. Do not write keys into the YAML.

```bash
export OPENAI_API_KEY=...
export DASHSCOPE_API_KEY=...      # DyTopo, and representative election for groups of 3+
export ALIYUN_MAAS_API_KEY=...    # the first three endpoints in the pool example
export TENCENT_MAAS_API_KEY=...   # hy4-flash in the pool example
```

### Heterogeneous agents

The checked-in example is `configs/models/heterogeneous_pool.example.yaml`. It contains no keys. Copy it to `heterogeneous_pool.yaml` in the same directory, replace each `base_url`, and export the two key variables above. The local file that holds keys is gitignored.

Each block under `agents` is one endpoint. Agent `i` calls endpoint `i % number of endpoints`. A call with no agent id, such as divergence location, uses the first endpoint. The example has 4 endpoints, so the default of 4 agents lines up one to one:

| Agent | Model | Key variable |
| --- | --- | --- |
| 0 | `qwen3.7-flash` | `ALIYUN_MAAS_API_KEY` |
| 1 | `stepfun/step-3.7-flash` | `ALIYUN_MAAS_API_KEY` |
| 2 | `ZHIPU/GLM-5.3-Flash` | `ALIYUN_MAAS_API_KEY` |
| 3 | `hy4-flash` | `TENCENT_MAAS_API_KEY` |

The example caps generation at 128000 tokens and sets the timeout to 1200 seconds.

```bash
cp configs/models/heterogeneous_pool.example.yaml configs/models/heterogeneous_pool.yaml
diverge-topo run --model configs/models/heterogeneous_pool.yaml
```

### DyTopo embeddings

DyTopo and the main method share this text-embedding endpoint. DyTopo uses it for query–key edges. The main method uses it when a group of three or more agents elects a representative. `configs/base.yaml` sends those calls to Alibaba Cloud Model Studio:

- model `qwen3.7-text-embedding`
- `https://dashscope.aliyuncs.com/compatible-mode/v1`
- key `DASHSCOPE_API_KEY`
- 1024 dimensions, batches of 20

Replace `base_url` if you use a workspace domain. Query–key edges are kept when cosine similarity is at least 0.4.

## Run the main method

From the repository root:

```bash
# single endpoint, the CLI default
diverge-topo run

# heterogeneous pool
diverge-topo run --model configs/models/heterogeneous_pool.yaml
```

The other defaults are `configs/methods/diverge_topo.yaml`, `configs/datasets/math500.yaml`, and `configs/base.yaml`. Useful flags:

```bash
diverge-topo run --model configs/models/heterogeneous_pool.yaml --limit 1
diverge-topo run --problem-id math-1 --problem-id math-2
diverge-topo run --no-resume          # rewrite finished problems
diverge-topo run --log-dir logs/pilot
```

`--resume` is on by default. A problem already present in the log is skipped.

### Resume after an interruption

If the process stops or the machine restarts, run the same command again. `--resume` is already on, so there is no extra flag.

Problems in the finished JSONL are skipped. A problem that has progress but no finished result continues from the last round that was fully written. A round that was still waiting for the model, and had not been written, runs again.

Failed problems are recorded in `logs/<run>.failures.jsonl`. They are not part of the finished results, and `diverge-topo analyze` does not count them as wrong answers. They are not in the completed set, so the same command runs them again.

Resume has to use the same method, model, dataset filters, and seed. If the configuration changed, the run refuses to start. Point `--log-dir` somewhere else, or add `--no-resume` to redo finished problems.

Do not start a second process on the same log. The second process exits.

These files sit beside the log:

```text
logs/<run>.progress.jsonl
logs/<run>.failures.jsonl
logs/<run>.meta.json
```

The main method samples 4 agents for up to 5 rounds. Answers are grouped by canonical form. One representative is chosen inside each group. Representatives judge the raw divergent step, swapping order. Losers continue from the verified prefix.

`stop_reason` on each finished problem is one of:

| Value | Meaning |
| --- | --- |
| `consensus` | Every agent shares one canonical answer |
| `tie` | The tournament produced no winner |
| `veto_stalemate` | Remaining pairs were already vetoed |
| `max_rounds` | The round limit was reached |

When the reason is not `consensus`, `readout.mode` records how the reported answer was chosen. Representatives are picked by embedding centrality plus structural rules, and the final answer follows anonymous verdict net scores before a majority vote. A continuation can refuse in five ways: three hard vetoes and two soft rollbacks.

## Baselines

Every baseline is a method YAML and the same `run` command. The matrix runs them as a Cartesian product.

```bash
# one baseline
diverge-topo run \
  --method configs/methods/mad_full.yaml \
  --model configs/models/heterogeneous_pool.yaml \
  --dataset configs/datasets/math500.yaml

# every method currently listed in the matrix
diverge-topo run --matrix configs/matrix.yaml
```

`--matrix` ignores `--method`, `--model`, and `--dataset`. The checked-in matrix uses `gpt41_mini` and MATH-500 only. Point `models` and `datasets` in `configs/matrix.yaml` at the pool and the benchmarks you want.

| Method | Config | What it does on the benchmark |
| --- | --- | --- |
| CoT | `configs/methods/cot_single.yaml` | One agent, temperature 0, one round |
| Self-Consistency | `configs/methods/self_consistency.yaml` | Four independent samples, then a majority vote |
| MAD | `configs/methods/mad_full.yaml` | Full debate for 3 rounds, then a majority vote |
| Sparse-MAD | `configs/methods/sparse_mad.yaml` | Debate on a ring where each agent has degree 2 |
| ReConcile | `configs/methods/reconcile.yaml` | Debate, then a vote weighted by reported confidence |
| Free-MAD | `configs/methods/free_mad.yaml` | Anti-conformity debate, then the trajectory score from the paper |
| AgentDropout | `configs/methods/agent_dropout.yaml` | Drops the most redundant agents, keeping at least 2 |
| AgentPrune | `configs/methods/agent_prune.yaml` | Keeps a low-rank subset of debate edges |
| DyTopo | `configs/methods/dytopo.yaml` | Connects agents when a query embedding matches a key embedding |
| diverge-topo | `configs/methods/diverge_topo.yaml` | Main method |

Ablations live in `configs/methods/ablations/`. Each one is still `diverge_topo`, with one switch turned off or opened: grouping, truncation, hidden group size, hidden answers, order swap, suffix masking, or rollback. Run one by passing its YAML to `--method`.

`configs/sensitivity/agents_4.yaml` is the same main method pinned at 4 agents. The method default is already 4.

## Benchmarks

MATH-500, AIME, LogiQA 2.0, and GPQA Diamond still point at placeholder rows under `data/samples/`. Before a paper run on those four, set `path` to your JSONL. The three benchmarks below are already the sampled slices in `data/benchmarks/`. Filters run at load time, so pointing `path` at a full release keeps the same draw.

| Dataset | Config | Matcher | What is loaded |
| --- | --- | --- | --- |
| MATH-500 | `configs/datasets/math500.yaml` | SymPy | Levels 4 and 5, then 100 rows, seed 42 |
| AIME 2024–2025 | `configs/datasets/aime_24_25.yaml` | SymPy | Every row in the file |
| LogiQA 2.0 | `configs/datasets/logiqa2.yaml` | multiple choice | 100 rows, seed 42 |
| GPQA Diamond | `configs/datasets/gpqa_diamond.yaml` | multiple choice | 100 rows, seed 42 |
| SmallMath | `configs/datasets/smallmath.yaml` | SymPy | All 100 level-6 problems, seed 42 |
| Omni-MATH-Rule | `configs/datasets/omni_math_rule.yaml` | rule grader | Difficulty 7 through 10, then 100 rows, seed 42 |
| Pencil Puzzle Bench | `configs/datasets/pencil_puzzle.yaml` | move replay | 5 puzzles from each of 20 types, seed 42 |

MATH-500 reads `level` from the row, or from `metadata.level`. Integers and labels such as `"Level 4"` both count. A row with no level is dropped. The remaining level 4 and 5 rows are then drawn down to 100.

LogiQA 2.0, GPQA Diamond, and the MATH-500 draw are without replacement. Rows are ordered by id, shuffled with `sample_seed`, and the first `sample_size` are kept. The same seed and the same file always produce the same 100 items. If the filtered file has fewer than 100 rows, every remaining row is kept. The placeholder files are in that situation, so a smoke run still sees all of their eligible items.

```yaml
levels: [4, 5]       # MATH-500, applied before the draw
sample_size: 100
sample_seed: 42
```

Each JSONL line is one object:

```json
{"id": "math-1", "question": "What is 1 + 1?", "answer": "2", "level": 4}
```

SmallMath is MathArena's level-6 set (CC BY-NC-SA 4.0). That level already has 100 problems, so the draw keeps the whole level. Omni-MATH-Rule uses difficulty on a closed interval from 7 to 10, which is tier T4, then draws 100 with seed 42. Its matcher is the Qwen2.5-Math / Omni-MATH-Rule `math_equal` rule grader: strings, numeric tolerance, tuples, matrices, and SymPy. MATH-500 and AIME stay on the original SymPy matcher.

Pencil Puzzle Bench takes the Golden 300 set and draws 5 puzzles from each of the 20 types. The stored answer is the puzz.link URL. A prediction is a JSON list of pzpr.js moves. Scoring replays those moves with `ppbench.Puzzle.isComplete()` and does not compare them to the official move string. Two different move lists that both finish the board count as the same answer. Install Node.js and the scorer before a pencil run:

```bash
uv pip install --python .venv/bin/python \
  "ppbench @ git+https://github.com/approximatelabs/pencil-puzzle-bench"
```

Regenerate the three slices with `.venv/bin/python scripts/prepare_benchmarks.py`. Full downloads stay in `data/official/` and are not committed.

`problem_id` / `uid`, `problem` / `prompt`, and `gold` / `gold_answer` / `target` are also read. Anything else is kept as metadata. The matrix in `configs/matrix.yaml` currently lists only MATH-500. Add the other dataset YAMLs under `datasets` to run them.

## Output

Finished problems are appended to one JSONL file:

```text
logs/<dataset>__<model>__<method>__<ablation>.jsonl
```

The main heterogeneous run is:

```text
logs/math500__heterogeneous_pool__diverge_topo__main.jsonl
```

Each line is `{"schema_version": 1, "episode": ...}`. The episode stores the final answer, correctness, `stop_reason`, token ledger, per-round groups, edges, verdicts, and trajectories. A problem that raises is written to `logs/<run>.failures.jsonl`, not to this file, and its id is printed at the end. Unfinished rounds are in `logs/<run>.progress.jsonl`. The configuration fingerprint for the run is `logs/<run>.meta.json`.

Two caches sit beside the log. `.cache/llm/` stores temperature-0 calls. `.cache/rollouts/` stores the shared first-round trajectories.

Aggregate tables are a second command:

```bash
diverge-topo analyze logs/math500__heterogeneous_pool__diverge_topo__main.jsonl
```

That writes `analysis_out/summary.csv`, `summary.tex`, `pareto_points.csv`, and `ablation_bars.csv`. `diverge-topo-analyze` is the same exporter.

## Tests

```bash
uv run pytest
```
