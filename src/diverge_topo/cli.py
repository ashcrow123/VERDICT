"""命令行入口。"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from rich.console import Console
from rich.table import Table

from diverge_topo.analysis.plot_exporter import export_report
from diverge_topo.analysis.slice_analyzer import analyze_episodes
from diverge_topo.config import load_experiment, load_matrix
from diverge_topo.paths import resolve_project_path
from diverge_topo.runner.checkpoint import CheckpointStore
from diverge_topo.runner.fingerprint import ConfigDriftError
from diverge_topo.runner.rollout_cache import SharedRolloutCache
from diverge_topo.runner.run_lock import RunBusyError
from diverge_topo.runtime import build_evaluator

console = Console()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diverge-topo",
        description="运行逻辑分叉动态拓扑实验，或从 JSONL 日志导出论文指标。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="运行单个实验或配置矩阵")
    run.add_argument("--base", default="configs/base.yaml")
    run.add_argument("--method", default="configs/methods/diverge_topo.yaml")
    run.add_argument("--model", default="configs/models/gpt41_mini.yaml")
    run.add_argument("--dataset", default="configs/datasets/math500.yaml")
    run.add_argument("--matrix", default=None, help="批量矩阵 YAML，设置后忽略单个 method/model/dataset")
    run.add_argument("--limit", type=int, default=None)
    run.add_argument("--problem-id", action="append", default=None)
    run.add_argument("--log-dir", default=None)
    run.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--quiet", action="store_true")

    analyze = sub.add_parser("analyze", help="从 JSONL 日志导出指标与绘图数据")
    analyze.add_argument("logs", nargs="+", help="一个或多个 JSONL 日志")
    analyze.add_argument("--out", default="analysis_out")
    return parser


def _print_summary(episodes: list[dict], failure_ids: list[str] | None = None) -> None:
    report = analyze_episodes(episodes)
    table = Table(title="实验结果")
    for column in ("方法", "题数", "准确率", "MRR", "通信词元", "拓扑词元", "可比总词元"):
        table.add_column(column)
    for key, item in report.items():
        if key == "__overall__":
            continue
        table.add_row(
            item.key,
            str(item.n),
            f"{item.accuracy:.3f}",
            "" if item.mrr is None else f"{item.mrr:.3f}",
            f"{item.mean_comm_tokens:.1f}",
            f"{item.mean_topo_tokens:.1f}",
            f"{item.mean_comparable_tokens:.1f}",
        )
    console.print(table)
    if failure_ids:
        console.print(f"[red]未写入正式结果的失败题：{', '.join(failure_ids)}[/red]")


async def _run_one(args, base, method, model, dataset, cache) -> int:
    config = load_experiment(base, method, model, dataset)
    problem_ids = set(args.problem_id) if args.problem_id else None
    evaluator = build_evaluator(
        config,
        rollout_cache=cache,
        limit=args.limit,
        problem_ids=problem_ids,
        resume=args.resume,
        quiet=args.quiet,
        log_dir=args.log_dir,
    )
    summary = await evaluator.run()
    console.print(f"日志：{evaluator.checkpoint.path}")
    _print_summary(summary.episodes, summary.failure_ids)
    return 1 if summary.failure_count else 0


async def _run_async(args) -> int:
    base_path = args.base
    method_path = args.method
    model_path = args.model
    dataset_path = args.dataset
    if args.matrix:
        matrix_preview = load_matrix(args.matrix)
        base_path = matrix_preview.base
        method_path = matrix_preview.methods[0]
        model_path = matrix_preview.models[0]
        dataset_path = matrix_preview.datasets[0]
    runtime = load_experiment(base_path, method_path, model_path, dataset_path).runtime
    cache = None
    if runtime.shared_rollout_cache.enabled:
        cache = SharedRolloutCache(resolve_project_path(runtime.shared_rollout_cache.directory), enabled=True)
    if args.matrix:
        matrix = load_matrix(args.matrix)
        status = 0
        for method in matrix.methods:
            for model in matrix.models:
                for dataset in matrix.datasets:
                    limit = args.limit if args.limit is not None else matrix.limit
                    copied = argparse.Namespace(**vars(args))
                    copied.limit = limit
                    code = await _run_one(copied, matrix.base, method, model, dataset, cache)
                    status = max(status, code)
        return status
    return await _run_one(args, args.base, args.method, args.model, args.dataset, cache)


def _load_logs(paths: list[str]) -> list[dict]:
    rows: list[dict] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files = sorted(path.glob("*.jsonl"))
        else:
            files = [path]
        for file_path in files:
            if file_path.name.endswith(".progress.jsonl") or file_path.name.endswith(".failures.jsonl"):
                continue
            rows.extend(CheckpointStore(file_path).load_dicts())
    return rows


def analyze_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从 JSONL 日志导出论文指标")
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--out", default="analysis_out")
    args = parser.parse_args(argv)
    episodes = _load_logs(args.logs)
    paths = export_report(episodes, args.out)
    _print_summary(episodes)
    for name, path in paths.items():
        console.print(f"{name}: {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "analyze":
        return analyze_main(args.logs + ["--out", args.out])
    try:
        return asyncio.run(_run_async(args))
    except KeyboardInterrupt:
        console.print("已中断。已完成的题目留在 JSONL 里，未完成的题目从最后一条已写完的轮次续跑。")
        return 130
    except ConfigDriftError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1
    except RunBusyError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
