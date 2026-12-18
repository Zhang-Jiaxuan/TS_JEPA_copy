#!/usr/bin/env python3
"""Summarize the loss-matching ablation jobs, without anchor or baseline."""

import argparse
import csv
import fnmatch
import json
import math
import re
import statistics
from pathlib import Path

DATASETS = ["weather", "ETTh1", "ETTh2", "ETTm1", "ETTm2"]
GROUPS = ["no_loss2", "no_pm", "no_match", "matched_pm"]
SEEDS = [2026]

# 与运行脚本保持一致。
WEIGHTS = {
    "weather": 1.0,
    "ETTh1": 1.0,
    "ETTh2": 1.0,
    "ETTm1": 0.003,
    "ETTm2": 0.01,
}

EXCLUDED_FILES = {
    "manifest.json",
    "config.json",
    "args.json",
    "status.json",
    "launcher_config.json",
}

def token_present(text, tokens):
    text = str(text).lower()
    return any(
        re.search(r"(^|[^a-z0-9])" + re.escape(t) + r"([^a-z0-9]|$)", text)
        for t in tokens
    )

def is_train_or_test(text):
    return token_present(text, ("train", "training", "test", "testing"))

def is_val(text):
    return token_present(text, ("val", "valid", "validation"))

def to_number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None

def metric_name(key):
    """Recognize mse / mae, including names such as val_mse."""
    text = str(key).strip().lower()
    parts = [p for p in re.split(r"[^a-z0-9]+", text) if p]

    if is_train_or_test(text):
        return None

    if text in ("mse", "mean_squared_error"):
        return "mse"
    if text in ("mae", "mean_absolute_error"):
        return "mae"
    if "mse" in parts:
        return "mse"
    if "mae" in parts:
        return "mae"
    return None

def find_candidates(obj, source, location, context="", inherited_split=""):
    """
    Extract MSE and MAE from the same dictionary.

    Context and split labels are used to exclude training/test metrics.
    Unlabeled metrics are allowed because the launcher requested val;
    they remain explicitly marked as unlabeled.
    """
    candidates = []

    if isinstance(obj, list):
        for index, item in enumerate(obj):
            candidates.extend(
                find_candidates(
                    item, source, f"{location}[{index}]",
                    context, inherited_split
                )
            )
        return candidates

    if not isinstance(obj, dict):
        return candidates

    local_split = inherited_split
    for key in ("split", "eval_split", "evaluation_split", "dataset_split"):
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            local_split = value.strip().lower()
            break

    if is_train_or_test(context) or is_train_or_test(local_split):
        return candidates

    found = {"mse": [], "mae": []}
    for key, value in obj.items():
        name = metric_name(key)
        number = to_number(value)
        if name is not None and number is not None:
            found[name].append((str(key), number))

    # Do not combine metrics from different records or conflicting keys.
    if len(found["mse"]) == 1 and len(found["mae"]) == 1:
        mse_key, mse = found["mse"][0]
        mae_key, mae = found["mae"][0]

        label_text = " ".join(
            [str(source), context, local_split, mse_key, mae_key]
        )
        candidates.append({
            "mse": mse,
            "mae": mae,
            "source": str(source),
            "location": location,
            "label": "explicit_val" if is_val(label_text) else "unlabeled",
        })

    for key, value in obj.items():
        if isinstance(value, (dict, list)):
            child_context = f"{context}/{key}"
            candidates.extend(
                find_candidates(
                    value, source, f"{location}.{key}",
                    child_context, local_split
                )
            )

    return candidates

def load_records(path):
    suffix = path.suffix.lower()

    if suffix == ".json":
        with path.open("r", encoding="utf-8-sig") as f:
            return [(json.load(f), "$")]

    if suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8-sig") as f:
            for line_number, line in enumerate(f, 1):
                if line.strip():
                    records.append((json.loads(line), f"line:{line_number}"))
        return records

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            return [
                (row, f"row:{row_number}")
                for row_number, row in enumerate(csv.DictReader(f), 2)
            ]

    return []

def read_job_status(job_dir):
    path = job_dir / "status.json"
    if not path.is_file():
        return "unknown", "no job-level status.json"

    try:
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        return "unknown", f"cannot read status.json: {exc}"

    if not isinstance(data, dict):
        return "unknown", "unrecognized status.json structure"

    status = str(data.get("status", "")).strip().lower()
    success = data.get("success")

    if success is False or status in {
        "failed", "failure", "error", "cancelled", "canceled"
    }:
        return "failed", status or "success=false"

    if success is True or status in {
        "success", "succeeded", "completed", "complete", "done"
    }:
        return "success", status or "success=true"

    return "unknown", f"unrecognized status: {status or '(empty)'}"

def expected_weights(dataset, group):
    weight = WEIGHTS[dataset]
    return {
        "no_loss2": (0.0, 1.0),
        "no_pm": (weight, 0.0),
        "no_match": (0.0, 0.0),
        "matched_pm": (weight, weight),
    }[group]

def same_pair(a, b):
    return (
        math.isclose(a["mse"], b["mse"], rel_tol=1e-10, abs_tol=1e-12)
        and math.isclose(a["mae"], b["mae"], rel_tol=1e-10, abs_tol=1e-12)
    )

def scan_job(job_dir, file_glob):
    candidates = []
    errors = []
    inspected = 0

    for path in sorted(job_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".json", ".jsonl", ".csv"}:
            continue
        if path.name.lower() in EXCLUDED_FILES:
            continue

        relative = path.relative_to(job_dir)
        if file_glob and not (
            fnmatch.fnmatch(str(relative), file_glob)
            or fnmatch.fnmatch(path.name, file_glob)
        ):
            continue

        # 排除名字明确表明是训练或测试记录的文件。
        if is_train_or_test(path.stem):
            continue

        inspected += 1
        try:
            records = load_records(path)
            for obj, location in records:
                candidates.extend(
                    find_candidates(
                        obj=obj,
                        source=relative,
                        location=location,
                        context=str(relative.parent),
                    )
                )
        except (OSError, UnicodeError, ValueError, csv.Error) as exc:
            errors.append(f"{relative}: {exc}")

    return candidates, errors, inspected

def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser(
        description="Summarize the current loss-matching ablations."
    )
    parser.add_argument(
        "--root",
        default="runs/loss_matching_ablation_val_001",
        help="运行脚本的 ROOT_OUT",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="汇总输出目录；默认为 ROOT_OUT/_summary",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
        help="预期种子，默认 2024 2026",
    )
    parser.add_argument(
        "--file-glob",
        default=None,
        help="可选：只扫描匹配的文件名或相对于 seed 目录的路径",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        parser.error(f"ROOT_OUT 不存在：{root}")

    out = Path(args.out) if args.out else root / "_summary"
    out.mkdir(parents=True, exist_ok=True)

    details = []
    audit = []

    for dataset in DATASETS:
        for group in GROUPS:
            if group == "matched_pm" and dataset not in {"ETTm1", "ETTm2"}:
                continue

            loss2_weight, pm_weight = expected_weights(dataset, group)

            for seed in args.seeds:
                job_dir = root / dataset / group / "jobs" / f"seed_{seed}"
                row = {
                    "dataset": dataset,
                    "group": group,
                    "seed": seed,
                    # 这是根据运行脚本推算的预期值，不是从配置中核验的值。
                    "expected_loss2_weight": loss2_weight,
                    "expected_pm_weight": pm_weight,
                    "job_status": "",
                    "result_status": "",
                    "mse": "",
                    "mae": "",
                    "metric_label": "",
                    "source_file": "",
                    "source_location": "",
                }

                info = {
                    "dataset": dataset,
                    "group": group,
                    "seed": seed,
                    "job_dir": str(job_dir),
                    "candidates": [],
                    "errors": [],
                }

                if not job_dir.is_dir():
                    row["job_status"] = "missing"
                    row["result_status"] = "missing_job"
                    details.append(row)
                    audit.append(info)
                    continue

                job_status, status_note = read_job_status(job_dir)
                row["job_status"] = job_status
                info["status_note"] = status_note

                candidates, errors, inspected = scan_job(
                    job_dir, args.file_glob
                )
                info["inspected_files"] = inspected
                info["candidates"] = candidates
                info["errors"] = errors

                if job_status == "failed":
                    row["result_status"] = "failed_job"
                elif not candidates:
                    row["result_status"] = "no_metrics_found"
                elif not all(same_pair(candidates[0], c) for c in candidates):
                    # 不按数值、时间或文件名猜测哪条是最终结果。
                    row["result_status"] = "ambiguous"
                else:
                    selected = candidates[0]
                    row.update({
                        "result_status": "ok",
                        "mse": selected["mse"],
                        "mae": selected["mae"],
                        "metric_label": selected["label"],
                        "source_file": selected["source"],
                        "source_location": selected["location"],
                    })

                details.append(row)
                audit.append(info)

    summaries = []
    for dataset in DATASETS:
        for group in GROUPS:
            if group == "matched_pm" and dataset not in {"ETTm1", "ETTm2"}:
                continue

            group_rows = [
                row for row in details
                if row["dataset"] == dataset and row["group"] == group
            ]
            usable = [row for row in group_rows if row["result_status"] == "ok"]

            mse_values = [float(row["mse"]) for row in usable]
            mae_values = [float(row["mae"]) for row in usable]
            loss2_weight, pm_weight = expected_weights(dataset, group)

            summaries.append({
                "dataset": dataset,
                "group": group,
                "expected_loss2_weight": loss2_weight,
                "expected_pm_weight": pm_weight,
                "expected_seeds": len(args.seeds),
                "valid_seeds": len(usable),
                "included_seeds": " ".join(str(row["seed"]) for row in usable),
                "mse_mean": statistics.mean(mse_values) if mse_values else "",
                "mse_sample_std": (
                    statistics.stdev(mse_values) if len(mse_values) >= 2 else ""
                ),
                "mae_mean": statistics.mean(mae_values) if mae_values else "",
                "mae_sample_std": (
                    statistics.stdev(mae_values) if len(mae_values) >= 2 else ""
                ),
            })

    detail_fields = [
        "dataset", "group", "seed",
        "expected_loss2_weight", "expected_pm_weight",
        "job_status", "result_status", "mse", "mae",
        "metric_label", "source_file", "source_location",
    ]
    summary_fields = [
        "dataset", "group",
        "expected_loss2_weight", "expected_pm_weight",
        "expected_seeds", "valid_seeds", "included_seeds",
        "mse_mean", "mse_sample_std",
        "mae_mean", "mae_sample_std",
    ]

    write_csv(out / "per_seed.csv", details, detail_fields)
    write_csv(out / "summary.csv", summaries, summary_fields)

    with (out / "audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\n输出目录：{out}")
    print("  per_seed.csv  每个种子的结果及来源")
    print("  summary.csv   各数据集、各消融组的均值和样本标准差")
    print("  audit.json    所有候选指标、文件读取错误和状态说明")
    print()

    for row in summaries:
        mse = f"{row['mse_mean']:.6f}" if row["mse_mean"] != "" else "—"
        mae = f"{row['mae_mean']:.6f}" if row["mae_mean"] != "" else "—"
        print(
            f"{row['dataset']:8s}  {row['group']:10s}  "
            f"n={row['valid_seeds']}/{row['expected_seeds']}  "
            f"MSE={mse:>10s}  MAE={mae:>10s}"
        )

    problems = [row for row in details if row["result_status"] != "ok"]
    unknown = [
        row for row in details
        if row["result_status"] == "ok" and row["job_status"] == "unknown"
    ]
    unlabeled = [
        row for row in details
        if row["result_status"] == "ok" and row["metric_label"] == "unlabeled"
    ]

    print(f"\n未能纳入汇总的运行：{len(problems)}")
    for row in problems:
        print(
            f"  {row['dataset']} / {row['group']} / seed {row['seed']}: "
            f"{row['result_status']}"
        )

    if unknown:
        print(f"注意：{len(unknown)} 个已汇总运行的 job 状态无法自动确认。")
    if unlabeled:
        print(
            f"注意：{len(unlabeled)} 个已汇总指标未显式标记为 val；"
            "其划分依赖原运行命令，请检查来源文件。"
        )

if __name__ == "__main__":
    main()