"""下载三个新基准的官方文件，并按仓库配置写成评测切片。

完整下载放在 data/official/，不提交。提交的是 data/benchmarks/ 里筛过的 JSONL。
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

from diverge_topo.config import DatasetConfig
from diverge_topo.paths import project_root
from diverge_topo.tasks.dataset_loader import load_dataset, load_jsonl, select_samples


ROOT = project_root()
OFFICIAL = ROOT / "data" / "official"
BENCH = ROOT / "data" / "benchmarks"

SMALLMATH_PARQUET = (
    "https://huggingface.co/datasets/MathArena/smallmath/resolve/main/data/train-00000-of-00001.parquet"
)
OMNI_JSONL = "https://raw.githubusercontent.com/KbsdJames/omni-math-rule/main/omni_math_rule.jsonl"
PENCIL_JSONL = (
    "https://raw.githubusercontent.com/approximatelabs/pencil-puzzle-bench/main/ppbench/bundled/golden_300.jsonl"
)


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        print(f"keep {path}")
        return
    print(f"download {url}")
    urllib.request.urlretrieve(url, path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {path}")


def _dump_selected(config: DatasetConfig, path: Path, fields: tuple[str, ...]) -> None:
    rows = []
    for sample in load_dataset(config):
        row = {"id": sample.id, "question": sample.question, "answer": sample.gold_answer}
        for field in fields:
            if field in sample.metadata:
                row[field] = sample.metadata[field]
        rows.append(row)
    _write_jsonl(path, rows)


def prepare_smallmath() -> None:
    parquet_path = OFFICIAL / "smallmath.parquet"
    full_path = OFFICIAL / "smallmath.jsonl"
    _download(SMALLMATH_PARQUET, parquet_path)
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    names = set(table.column_names)
    rows = []
    for record in table.to_pylist():
        sample_id = record.get("stable_id") or record.get("problem_idx")
        rows.append(
            {
                "id": str(sample_id),
                "question": record["problem"],
                "answer": str(record["answer"]),
                "level": int(record["level"]),
                "source": record.get("source") if "source" in names else None,
            }
        )
    _write_jsonl(full_path, rows)
    config = DatasetConfig(
        name="smallmath",
        path=str(full_path.relative_to(ROOT)),
        matcher="math_sympy",
        levels=[1, 2, 3, 4, 5, 6],
        sample_size=100,
        sample_seed=529,
    )
    _dump_selected(config, BENCH / "smallmath.jsonl", ("level",))


def prepare_omni() -> None:
    source = OFFICIAL / "omni_math_rule.jsonl"
    full_path = OFFICIAL / "omni_math_rule_normalized.jsonl"
    _download(OMNI_JSONL, source)
    rows = []
    with source.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if index == 1:
                print("omni keys", sorted(record))
            sample_id = record.get("id") or record.get("problem_id") or record.get("idx") or index
            question = record.get("problem") or record.get("question")
            answer = record.get("answer")
            if question is None or answer is None:
                raise ValueError(f"omni row {index} has no problem/answer")
            rows.append(
                {
                    "id": str(sample_id),
                    "question": question,
                    "answer": answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False),
                    "difficulty": record.get("difficulty"),
                }
            )
    _write_jsonl(full_path, rows)
    config = DatasetConfig(
        name="omni_math_rule",
        path=str(full_path.relative_to(ROOT)),
        matcher="math_rule",
        difficulty_min=7,
        difficulty_max=10,
        sample_size=100,
        sample_seed=42,
    )
    pool = load_jsonl(full_path)
    t4 = select_samples(pool, difficulty_min=7, difficulty_max=10)
    print(f"omni T4 rows before the draw: {len(t4)}")
    _dump_selected(config, BENCH / "omni_math_rule.jsonl", ("difficulty",))


def _pencil_question(puzzle) -> str:
    from ppbench.pzprjs import lookup_errorcode

    rules = ""
    try:
        rules = str(puzzle.puzzle_info.rules)
    except Exception:
        rules = puzzle.get_rules_text()
    failures = []
    try:
        for failcode, boardstate, *_rest in puzzle.puzzle_info.debugData.failcheck:
            messages = lookup_errorcode(puzzle.pid, failcode)
            failures.append(f"{boardstate} --> {messages}")
    except Exception:
        failures = []
    failure_text = "\n".join(failures)
    board = puzzle.get_string_repr()
    parts = [
        f"Puzzle type: {puzzle.pid}",
        "Put the final answer in \\boxed{} as a JSON list of pzpr.js moves.",
        'Example: \\boxed{["mouse,left,1,1", "mouse,right,3,1"]}',
        "A drag is written mouse,left,x1,y1,x2,y2.",
        "",
        "Rules:",
        rules,
    ]
    if failure_text:
        parts.extend(["", "Examples of failures (board state -> test-case-failure):", failure_text])
    parts.extend(["", "Board:", board])
    return "\n".join(parts)


def prepare_pencil() -> None:
    from ppbench.puzzle import Puzzle

    source = OFFICIAL / "pencil_golden_300.jsonl"
    full_path = OFFICIAL / "pencil_golden_300_normalized.jsonl"
    _download(PENCIL_JSONL, source)
    rows = []
    rule_cache: dict[str, str] = {}
    with source.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if index == 1:
                print("pencil keys", sorted(record))
            url = record["puzzlink_url"]
            pid = str(record["pid"])
            digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:10]
            if pid not in rule_cache:
                puzzle = Puzzle.from_url(url)
                rule_cache[pid] = _pencil_question(puzzle).split("\n\nBoard:\n", 1)[0]
                board = puzzle.get_string_repr()
            else:
                puzzle = Puzzle.from_url(url)
                board = puzzle.get_string_repr()
            question = rule_cache[pid] + "\n\nBoard:\n" + board
            rows.append(
                {
                    "id": f"{pid}:{digest}",
                    "question": question,
                    "answer": url,
                    "pid": pid,
                    "puzzlink_url": url,
                    "number_required_moves": record.get("number_required_moves"),
                }
            )
            if index % 20 == 0:
                print(f"rendered {index} puzzles")
    _write_jsonl(full_path, rows)
    config = DatasetConfig(
        name="pencil_puzzle",
        path=str(full_path.relative_to(ROOT)),
        matcher="pencil_puzzle",
        stratum_field="pid",
        per_stratum=5,
        sample_seed=42,
        initial_prompt="pencil_initial.j2",
    )
    selected = load_dataset(config)
    counts: dict[str, int] = {}
    for sample in selected:
        counts[str(sample.metadata["pid"])] = counts.get(str(sample.metadata["pid"]), 0) + 1
    print("pencil stratum counts", counts)
    _dump_selected(config, BENCH / "pencil_puzzle.jsonl", ("pid", "puzzlink_url", "number_required_moves"))


def main() -> None:
    prepare_smallmath()
    prepare_omni()
    prepare_pencil()


if __name__ == "__main__":
    main()
