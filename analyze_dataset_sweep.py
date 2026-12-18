#!/usr/bin/env python3
"""
Analyze outputs from run_dataset_sweep.py.

Reads:
  sweep_manifest.json
  groups.json
  all_metrics.csv
  per-run config.json, eval.json, train.jsonl and manifest.json

Writes a NEW output directory:
  analysis.md
  metrics_clean.csv
  paired_differences.csv
  paired_summary.csv
  diagnostics_last.csv
  warnings.txt

No checkpoints are loaded and no experiment files are modified.
"""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


CONFIG_FIELDS = (
    "epochs",
    "eval_epochs",
    "batch_size",
    "pretrain_lr",
    "eval_lr",
    "ema_momentum",
    "ipe_scale",
    "ratio_patches",
    "mask_ratio",
    "embed_dim",
    "encoder_nhead",
    "encoder_layers",
    "encoder_kernel_size",
    "predictor_embed",
    "predictor_nhead",
    "predictor_layers",
    "prior_nhead",
    "prior_layers",
    "stat_dim",
    "projection_seed",
    "ridge",
    "pm_weight",
    "loss3_weight",
    "warmup_epochs",
    "var_encoder_weight",
    "var_prior_weight",
    "var_target_std",
    "eval_split",
)

DIAG_FIELDS = (
    "loss1_mean",
    "loss2_mean",
    "loss_pm_mean",
    "loss3_mean",
    "var_encoder_mean",
    "var_prior_mean",
    "prior_holdout",
    "grad_loss1",
    "grad_loss2_weighted",
    "grad_ratio",
    "grad_cosine",
    "online_slot_batch_var",
    "prior_batch_var",
    "prior_time_var",
    "pairs_mean_per_batch",
    "zero_pair_batch_fraction",
    "loss2_weight_effective",
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Analyze validation results from run_dataset_sweep.py."
    )
    p.add_argument(
        "--input", required=True,
        help="Existing sweep output directory.",
    )
    p.add_argument(
        "--output", required=True,
        help="New analysis directory; must not already exist.",
    )
    p.add_argument(
        "--exclude-seeds", nargs="*", type=int, default=[42],
        help="Seeds excluded from analysis; default: 42.",
    )
    p.add_argument(
        "--subset-seeds", nargs="*", type=int,
        default=[2024, 2026, 2027],
        help=(
            "Additional seed subset to report separately. "
            "Default: 2024 2026 2027."
        ),
    )
    return p.parse_args()


def read_json(path, warnings, required=False):
    if not path.is_file():
        message = f"Missing file: {path}"
        if required:
            raise RuntimeError(message)
        warnings.append(message)
        return None
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        if required:
            raise RuntimeError(f"Cannot read {path}: {exc}") from exc
        warnings.append(f"Cannot read {path}: {exc}")
        return None


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def find_manifest(run_dir, boundary, warnings):
    """Search upward from run_dir, but never above the sweep directory."""
    try:
        run_dir.resolve().relative_to(boundary.resolve())
    except ValueError:
        warnings.append(f"Run directory is outside sweep directory: {run_dir}")
        return None

    current = run_dir
    while True:
        path = current / "manifest.json"
        if path.is_file():
            return read_json(path, warnings)
        if current.resolve() == boundary.resolve():
            return None
        if current.parent == current:
            return None
        current = current.parent


def load_last_diagnostic(path, warnings):
    if not path.is_file():
        warnings.append(f"Missing training log: {path}")
        return None

    last = None
    try:
        with path.open(encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    warnings.append(f"{path}:{line_no}: invalid JSON: {exc}")
                    continue

                epoch = row.get("epoch")
                if not isinstance(epoch, int):
                    continue
                if not any(
                    row.get(field) is not None
                    for field in (
                        "grad_ratio",
                        "prior_holdout",
                        "online_slot_batch_var",
                        "prior_batch_var",
                    )
                ):
                    continue

                if last is None or epoch > last["epoch"]:
                    last = row
    except OSError as exc:
        warnings.append(f"Cannot read {path}: {exc}")
        return None

    if last is None:
        warnings.append(f"No diagnostic row found: {path}")
    return last


def load_records(sweep, exclude, warnings):
    path = sweep / "all_metrics.csv"
    if not path.is_file():
        raise RuntimeError(f"Missing metrics: {path}")

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {
            "dataset", "config", "mode", "loss2_weight", "seed",
            "mse", "mae", "eval_split", "run_dir",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"{path}: missing columns {sorted(missing)}")
        raw_rows = list(reader)

    records = []
    seen = set()
    excluded_count = 0

    for row in raw_rows:
        try:
            seed = int(row["seed"])
        except ValueError as exc:
            raise RuntimeError(f"Invalid seed in {path}: {row['seed']}") from exc

        if seed in exclude:
            excluded_count += 1
            continue

        key = (row["dataset"], row["config"], seed)
        if key in seen:
            raise RuntimeError(f"Duplicate dataset/config/seed: {key}")
        seen.add(key)

        mse = number(row["mse"])
        mae = number(row["mae"])
        weight = number(row["loss2_weight"])
        if mse is None or mae is None or weight is None:
            warnings.append(f"{key}: invalid metric or loss2 weight; skipped.")
            continue

        run_dir = Path(row["run_dir"]).expanduser()
        if not run_dir.is_absolute():
            run_dir = (Path.cwd() / run_dir).resolve()

        cfg = read_json(run_dir / "config.json", warnings)
        evaluation = read_json(run_dir / "eval.json", warnings)
        manifest = find_manifest(run_dir, sweep, warnings)

        cfg_args = (cfg or {}).get("args") or {}
        eval_split = (evaluation or {}).get("eval_split")
        recorded_split = row.get("eval_split")

        if recorded_split != "val" or eval_split != "val":
            warnings.append(
                f"{key}: expected val, CSV={recorded_split!r}, "
                f"eval.json={eval_split!r}."
            )

        if cfg:
            identity = (
                cfg.get("dataset"), cfg.get("mode"), cfg.get("seed")
            )
            expected = (row["dataset"], row["mode"], seed)
            if identity != expected:
                warnings.append(f"{key}: config identity {identity} != {expected}.")

            if cfg_args.get("eval_split") != "val":
                warnings.append(
                    f"{key}: config eval_split={cfg_args.get('eval_split')!r}."
                )

            if cfg_args.get("modes") != [row["mode"]]:
                warnings.append(
                    f"{key}: config modes={cfg_args.get('modes')!r}; "
                    f"expected [{row['mode']!r}]."
                )

            config_weight = number(cfg_args.get("loss2_weight"))
            if config_weight is None or not math.isclose(
                config_weight, weight, rel_tol=1e-9, abs_tol=1e-12
            ):
                warnings.append(
                    f"{key}: CSV/config loss2_weight mismatch or missing."
                )

        if evaluation:
            for metric, value in (("mse", mse), ("mae", mae)):
                ev_value = number(evaluation.get(metric))
                if ev_value is None or not math.isclose(
                    ev_value, value, rel_tol=1e-7, abs_tol=1e-12
                ):
                    warnings.append(
                        f"{key}: CSV/eval.json {metric} mismatch or missing."
                    )

        data_entry = ((manifest or {}).get("data") or {}).get(row["dataset"]) or {}

        records.append({
            "dataset": row["dataset"],
            "config": row["config"],
            "mode": row["mode"],
            "loss2_weight": weight,
            "seed": seed,
            "mse": mse,
            "mae": mae,
            "eval_split": recorded_split,
            "eval_seed": (evaluation or {}).get("eval_seed"),
            "windows": row.get("windows", ""),
            "normalization_note": (evaluation or {}).get("normalization"),
            "checkpoint": row.get("checkpoint", ""),
            "run_dir": str(run_dir),
            "_args": cfg_args,
            "_data_sha256": data_entry.get("sha256"),
            "_source_sha256": (manifest or {}).get("source_sha256") or {},
        })

    return records, excluded_count


def check_protocol(a, b, warnings, label):
    """Compare recorded metadata only; this is not proof of equivalence."""
    for field in CONFIG_FIELDS:
        av = a["_args"].get(field)
        bv = b["_args"].get(field)
        if av is None or bv is None:
            warnings.append(f"{label}: missing recorded config field {field}.")
        elif av != bv:
            warnings.append(f"{label}: {field} differs: {av!r} vs {bv!r}.")

    if a["eval_seed"] is None or b["eval_seed"] is None:
        warnings.append(f"{label}: eval_seed missing.")
    elif a["eval_seed"] != b["eval_seed"]:
        warnings.append(f"{label}: eval_seed differs.")

    if a["windows"] and b["windows"] and a["windows"] != b["windows"]:
        warnings.append(f"{label}: number of evaluation windows differs.")

    ah, bh = a["_data_sha256"], b["_data_sha256"]
    if not ah or not bh:
        warnings.append(f"{label}: dataset hash missing.")
    elif ah != bh:
        warnings.append(f"{label}: dataset hash differs.")

    sources = set(a["_source_sha256"]) | set(b["_source_sha256"])
    if not sources:
        warnings.append(f"{label}: source hashes missing.")
    for name in sorted(sources):
        x = a["_source_sha256"].get(name)
        y = b["_source_sha256"].get(name)
        if not x or not y:
            warnings.append(f"{label}: source hash missing for {name}.")
        elif x != y:
            warnings.append(f"{label}: source hash differs for {name}.")


def make_pairs(records, warnings):
    index = {(r["dataset"], r["seed"], r["config"]): r for r in records}
    pairs = []

    for current in records:
        if current["mode"] != "v":
            continue

        references = ["baseline"]
        if current["config"] != "v0":
            references.append("v0")

        for ref_name in references:
            key = (current["dataset"], current["seed"], ref_name)
            ref = index.get(key)
            label = (
                f"{current['dataset']}/{current['config']}/"
                f"seed={current['seed']}/vs_{ref_name}"
            )
            if ref is None:
                warnings.append(f"{label}: matching reference missing.")
                continue

            if ref_name == "baseline" and ref["mode"] != "baseline":
                warnings.append(f"{label}: reference mode is not baseline.")
            if ref_name == "v0" and ref["mode"] != "v":
                warnings.append(f"{label}: reference mode is not v.")

            check_protocol(current, ref, warnings, label)
            row = {
                "dataset": current["dataset"],
                "config": current["config"],
                "loss2_weight": current["loss2_weight"],
                "seed": current["seed"],
                "reference": ref_name,
            }
            for metric in ("mse", "mae"):
                value = current[metric]
                ref_value = ref[metric]
                difference = value - ref_value
                row[f"{metric}_current"] = value
                row[f"{metric}_reference"] = ref_value
                row[f"{metric}_diff"] = difference
                row[f"{metric}_relative_pct"] = (
                    100.0 * difference / ref_value if ref_value != 0 else None
                )
            pairs.append(row)

    return pairs


def std(values):
    return statistics.stdev(values) if len(values) > 1 else None


def make_summary(pairs, subset):
    output = []
    groups = defaultdict(list)

    for row in pairs:
        key = (
            row["dataset"], row["config"],
            row["loss2_weight"], row["reference"],
        )
        groups[key].append(row)

    for (dataset, config, weight, ref), rows in sorted(groups.items()):
        selections = [("all", rows)]
        if subset:
            selections.append((
                "specified_subset",
                [r for r in rows if r["seed"] in subset],
            ))

        for subset_name, selected in selections:
            if not selected:
                continue
            summary = {
                "dataset": dataset,
                "config": config,
                "loss2_weight": weight,
                "reference": ref,
                "seed_group": subset_name,
                "seeds": " ".join(str(r["seed"]) for r in sorted(
                    selected, key=lambda x: x["seed"]
                )),
                "n_pairs": len(selected),
            }
            for metric in ("mse", "mae"):
                values = [r[f"{metric}_current"] for r in selected]
                refs = [r[f"{metric}_reference"] for r in selected]
                diffs = [r[f"{metric}_diff"] for r in selected]
                ref_mean = statistics.mean(refs)
                summary[f"{metric}_mean"] = statistics.mean(values)
                summary[f"{metric}_reference_mean"] = ref_mean
                summary[f"{metric}_diff_mean"] = statistics.mean(diffs)
                summary[f"{metric}_diff_std"] = std(diffs)
                summary[f"{metric}_relative_pct_of_means"] = (
                    100.0 * statistics.mean(diffs) / ref_mean
                    if ref_mean != 0 else None
                )
                summary[f"{metric}_wins"] = sum(d < 0 for d in diffs)
                summary[f"{metric}_ties"] = sum(d == 0 for d in diffs)
                summary[f"{metric}_losses"] = sum(d > 0 for d in diffs)
            output.append(summary)

    return output


def make_diagnostics(records, warnings):
    rows = []
    for record in records:
        if record["mode"] != "v":
            continue

        path = Path(record["run_dir"]) / "train.jsonl"
        diag = load_last_diagnostic(path, warnings)
        if diag is None:
            continue

        expected_epochs = record["_args"].get("epochs")
        if isinstance(expected_epochs, int) and diag["epoch"] != expected_epochs - 1:
            warnings.append(
                f"{path}: last diagnostic epoch {diag['epoch']}, "
                f"expected final epoch {expected_epochs - 1}."
            )

        row = {
            "dataset": record["dataset"],
            "config": record["config"],
            "loss2_weight": record["loss2_weight"],
            "seed": record["seed"],
            "epoch": diag["epoch"],
            "run_dir": record["run_dir"],
        }
        for field in DIAG_FIELDS:
            row[field] = diag.get(field)
        rows.append(row)
    return rows


def check_plan(sweep_manifest, records, excluded, warnings):
    if not sweep_manifest:
        return

    if sweep_manifest.get("smoke"):
        warnings.append(
            "This sweep is marked smoke=true. "
            "Its metrics must not be used for model selection."
        )

    expected_seeds = set(sweep_manifest.get("seeds") or []) - excluded
    plan = sweep_manifest.get("plan") or {}
    actual = {(r["dataset"], r["config"], r["seed"]) for r in records}

    for dataset, configs in plan.items():
        for entry in configs:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                warnings.append(f"Unrecognized plan entry: {dataset}: {entry!r}")
                continue
            config, mode, weight = entry[:3]
            for seed in sorted(expected_seeds):
                key = (dataset, config, seed)
                if key not in actual:
                    warnings.append(f"Planned result missing: {key}")

    expected = {
        (dataset, entry[0], seed)
        for dataset, configs in plan.items()
        for entry in configs
        if isinstance(entry, (list, tuple)) and len(entry) >= 3
        for seed in expected_seeds
    }
    for key in sorted(actual - expected):
        warnings.append(f"Result not listed in sweep plan: {key}")


def fmt(value):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def make_report(records, pairs, summaries, diagnostics, warnings,
                manifest, excluded_count, subset):
    datasets = sorted({r["dataset"] for r in records})
    seeds = sorted({r["seed"] for r in records})
    lines = [
        "# 数据集专属权重实验分析",
        "",
        f"- 数据集：{', '.join(datasets) or '无'}",
        f"- 纳入种子：{', '.join(map(str, seeds)) or '无'}",
        f"- 被排除的结果记录数：{excluded_count}",
        f"- 有效结果记录：{len(records)}",
        f"- 成功配对：{len(pairs)}",
        f"- 最后诊断记录：{len(diagnostics)}",
        f"- Smoke test：{bool((manifest or {}).get('smoke'))}",
        "",
        "差值 = 当前 V 配置 − 参考配置；负数表示误差更低。",
        "以下相对百分比是配对样本的平均差值除以参考均值，"
        "不是逐种子百分比的简单平均。",
        "",
        "## 1. 全部纳入种子的配对汇总",
        "",
        "| 数据集 | 配置 | loss2 | 参考 | 种子 | MSE 差值均值 | "
        "MSE 相对变化 | MSE 胜/平/负 | MAE 差值均值 | MAE 胜/平/负 |",
        "|---|---|---:|---|---|---:|---:|---|---:|---|",
    ]

    for r in summaries:
        if r["seed_group"] != "all":
            continue
        lines.append(
            f"| {cell(r['dataset'])} | {cell(r['config'])} | "
            f"{fmt(r['loss2_weight'])} | {cell(r['reference'])} | "
            f"{cell(r['seeds'])} | {fmt(r['mse_diff_mean'])} | "
            f"{fmt(r['mse_relative_pct_of_means'])}% | "
            f"{r['mse_wins']}/{r['mse_ties']}/{r['mse_losses']} | "
            f"{fmt(r['mae_diff_mean'])} | "
            f"{r['mae_wins']}/{r['mae_ties']}/{r['mae_losses']} |"
        )

    lines += [
        "",
        "## 2. 指定种子子集",
        "",
        f"指定种子：{', '.join(map(str, sorted(subset))) or '无'}。",
        "实际使用的种子见表；这些种子是否真正独立于此前调参，"
        "需要结合实验历史人工确认。",
        "",
        "| 数据集 | 配置 | 参考 | 实际种子 | MSE 差值均值 | "
        "MSE 胜/平/负 | MAE 差值均值 |",
        "|---|---|---|---|---:|---|---:|",
    ]

    for r in summaries:
        if r["seed_group"] != "specified_subset":
            continue
        lines.append(
            f"| {cell(r['dataset'])} | {cell(r['config'])} | "
            f"{cell(r['reference'])} | {cell(r['seeds'])} | "
            f"{fmt(r['mse_diff_mean'])} | "
            f"{r['mse_wins']}/{r['mse_ties']}/{r['mse_losses']} | "
            f"{fmt(r['mae_diff_mean'])} |"
        )

    lines += [
        "",
        "## 3. 逐种子和诊断",
        "",
        "- `metrics_clean.csv`：逐种子原始指标。",
        "- `paired_differences.csv`：逐种子相对 baseline、V0 的差值。",
        "- `paired_summary.csv`：均值、配对差值标准差、胜平负。",
        "- `diagnostics_last.csv`：最后一条可用诊断记录。",
        "",
        "诊断值通常来自一个 batch；online 方差是投影空间代理指标，"
        "不能单独证明完整 encoder 是否坍塌。"
        "prior 方差大或 holdout 误差低，也不单独证明动力学更有意义。",
        "",
        "## 4. 核查警告",
        "",
        "完整警告见 `warnings.txt`。这些检查仅比较已记录信息；"
        "没有警告也不能证明训练集归一化、时间划分或所有参数正确。",
        "",
    ]

    unique = sorted(set(warnings))
    if unique:
        lines.extend(f"- {cell(w)}" for w in unique[:100])
        if len(unique) > 100:
            lines.append(f"- 另有 {len(unique) - 100} 条，见 `warnings.txt`。")
    else:
        lines.append("- 未检测到脚本覆盖范围内的警告。")

    lines += [
        "",
        "## 5. 使用注意",
        "",
        "- 每个数据集可独立选择权重；不同数据集不强制统一。",
        "- 用验证集选配置；不要据测试集挑选权重。",
        "- 如果此前已观察部分种子或测试集，报告时说明这一点。",
        "- 同种子配对不保证训练过程中的所有随机操作逐步一致。",
        "- 若有失败或协议警告，先核对再解释比较结果。",
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    sweep = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()

    if not sweep.is_dir():
        raise SystemExit(f"Input directory does not exist: {sweep}")
    if output.exists():
        raise SystemExit(f"Output already exists: {output}")

    warnings = []
    manifest = read_json(sweep / "sweep_manifest.json", warnings, required=True)
    statuses = read_json(sweep / "groups.json", warnings)

    if statuses is not None:
        for status in statuses:
            if status.get("status") != "success":
                warnings.append(
                    f"Group not successful: {status.get('dataset')}/"
                    f"{status.get('config')}: {status.get('error')}"
                )

    excluded = set(args.exclude_seeds)
    subset = set(args.subset_seeds) - excluded
    records, excluded_count = load_records(sweep, excluded, warnings)
    if not records:
        raise SystemExit("No valid records remain after filtering.")

    check_plan(manifest, records, excluded, warnings)
    pairs = make_pairs(records, warnings)
    summaries = make_summary(pairs, subset)
    diagnostics = make_diagnostics(records, warnings)

    output.mkdir(parents=True, exist_ok=False)

    metric_fields = [
        "dataset", "config", "mode", "loss2_weight", "seed",
        "mse", "mae", "eval_split", "eval_seed", "windows",
        "normalization_note", "checkpoint", "run_dir",
    ]
    pair_fields = [
        "dataset", "config", "loss2_weight", "seed", "reference",
        "mse_current", "mse_reference", "mse_diff", "mse_relative_pct",
        "mae_current", "mae_reference", "mae_diff", "mae_relative_pct",
    ]
    summary_fields = [
        "dataset", "config", "loss2_weight", "reference", "seed_group",
        "seeds", "n_pairs",
        "mse_mean", "mse_reference_mean", "mse_diff_mean", "mse_diff_std",
        "mse_relative_pct_of_means", "mse_wins", "mse_ties", "mse_losses",
        "mae_mean", "mae_reference_mean", "mae_diff_mean", "mae_diff_std",
        "mae_relative_pct_of_means", "mae_wins", "mae_ties", "mae_losses",
    ]
    diag_fields = [
        "dataset", "config", "loss2_weight", "seed", "epoch",
        *DIAG_FIELDS, "run_dir",
    ]

    write_csv(output / "metrics_clean.csv", records, metric_fields)
    write_csv(output / "paired_differences.csv", pairs, pair_fields)
    write_csv(output / "paired_summary.csv", summaries, summary_fields)
    write_csv(output / "diagnostics_last.csv", diagnostics, diag_fields)

    unique_warnings = sorted(set(warnings))
    (output / "warnings.txt").write_text(
        "\n".join(unique_warnings) + ("\n" if unique_warnings else ""),
        encoding="utf-8",
    )
    report = make_report(
        records, pairs, summaries, diagnostics, warnings,
        manifest, excluded_count, subset,
    )
    (output / "analysis.md").write_text(report, encoding="utf-8")

    print(f"Results: {len(records)}")
    print(f"Pairs: {len(pairs)}")
    print(f"Diagnostics: {len(diagnostics)}")
    print(f"Warnings: {len(unique_warnings)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"Analysis failed: {exc}")