"""导出论文用 CSV 与 LaTeX 表，以及帕累托 / 消融绘图数据。"""

from __future__ import annotations

import csv
from pathlib import Path

from diverge_topo.analysis.slice_analyzer import SliceMetrics, analyze_episodes


def _esc(value: object) -> str:
    text = "" if value is None else str(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("_", r"\_")
    )


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def _rows(report: dict[str, SliceMetrics]) -> list[dict[str, str]]:
    rows = []
    for item in report.values():
        rows.append(
            {
                "method": item.key,
                "n": str(item.n),
                "accuracy": _fmt(item.accuracy),
                "mrr": _fmt(item.mrr),
                "majority_retention": _fmt(item.majority_retention),
                "judge_accuracy": _fmt(item.judge_accuracy),
                "mean_comm_tokens": _fmt(item.mean_comm_tokens, 1),
                "mean_topo_tokens": _fmt(item.mean_topo_tokens, 1),
                "mean_total_tokens": _fmt(item.mean_total_tokens, 1),
                "mean_comparable_tokens": _fmt(item.mean_comparable_tokens, 1),
                "mean_elapsed_sec": _fmt(item.mean_elapsed_sec, 2),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _latex_table(rows: list[dict[str, str]]) -> str:
    columns = [
        "method",
        "n",
        "accuracy",
        "mrr",
        "majority_retention",
        "judge_accuracy",
        "mean_comm_tokens",
        "mean_topo_tokens",
        "mean_comparable_tokens",
    ]
    header = " & ".join(_esc(column) for column in columns) + r" \\"
    body = []
    for row in rows:
        if row["method"] == "__overall__":
            continue
        body.append(" & ".join(_esc(row[column]) for column in columns) + r" \\")
    return "\n".join(
        [
            r"\begin{tabular}{lrrrrrrrr}",
            r"\hline",
            header,
            r"\hline",
            *body,
            r"\hline",
            r"\end{tabular}",
            "",
        ]
    )


def export_report(episodes: list[dict], out_dir: str | Path) -> dict[str, Path]:
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report = analyze_episodes(episodes)
    rows = _rows(report)
    summary_csv = destination / "summary.csv"
    summary_tex = destination / "summary.tex"
    pareto_csv = destination / "pareto_points.csv"
    ablation_csv = destination / "ablation_bars.csv"
    _write_csv(summary_csv, rows)
    summary_tex.write_text(_latex_table(rows), encoding="utf-8")
    pareto_rows = [
        {
            "method": row["method"],
            "accuracy": row["accuracy"],
            "mean_comparable_tokens": row["mean_comparable_tokens"],
            "mean_comm_tokens": row["mean_comm_tokens"],
            "mean_topo_tokens": row["mean_topo_tokens"],
        }
        for row in rows
        if row["method"] != "__overall__"
    ]
    _write_csv(pareto_csv, pareto_rows)
    ablation_rows = [row for row in pareto_rows if "/" in row["method"] or row["method"].startswith("abl")]
    if not ablation_rows:
        ablation_rows = pareto_rows
    _write_csv(
        ablation_csv,
        [
            {
                "method": row["method"],
                "accuracy": row["accuracy"],
                "mean_comparable_tokens": row["mean_comparable_tokens"],
            }
            for row in ablation_rows
        ],
    )
    return {
        "summary_csv": summary_csv,
        "summary_tex": summary_tex,
        "pareto_csv": pareto_csv,
        "ablation_csv": ablation_csv,
    }
