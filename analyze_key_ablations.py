#!/usr/bin/env python3
"""
Analyze TS-JEPA key ablations with paired seeds.

Standard library only. Does not modify experiment directories.

Expected ablation layout:
    ABLATION_ROOT/<dataset>/<group>/.../eval.json

Groups:
    no_lag, no_loss3, shuffled_time, iid_prior

Reference roots may be supplied multiple times. A reference root may
contain results for several datasets. The script filters by mode and,
for V-anchor, by the candidate loss2_weight.

Outputs:
    inventory.csv
    paired_seeds.csv
    paired_summary.csv
    warnings.csv
    report.md

Notes:
- eval.json is preferred. results.csv is used as a fallback.
- Reference roots must identify a unique run per dataset/group/seed.
- Unknown split or V weight is excluded unless explicitly allowed.
- Warnings about missing metadata mean comparability is not established.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


DATASETS = {
    "weather": ("weather", 1.0),
    "etth1": ("ETTh1", 1.0),
    "etth2": ("ETTh2", 1.0),
    "ettm1": ("ETTm1", 0.003),
    "ettm2": ("ETTm2", 0.01),
}

ABLATIONS = {
    "no_lag": ("no-lag", 0.01),
    "no_loss3": ("none", 0.0),
    "shuffled_time": ("shuffled-time", 0.01),
    "iid_prior": ("iid-prior", 0.0),
}

COMMON_ARGS = (
    "epochs", "eval_epochs", "batch_size",
    "pretrain_lr", "eval_lr", "ema_momentum", "ipe_scale",
    "ratio_patches", "mask_ratio", "embed_dim",
    "encoder_nhead", "encoder_layers", "encoder_kernel_size",
    "predictor_embed", "predictor_nhead", "predictor_layers",
    "prior_nhead", "prior_layers", "stat_dim", "projection_seed",
    "ridge", "pm_weight", "warmup_epochs",
    "var_encoder_weight", "var_prior_weight", "var_target_std",
    "eval_split",
)


def load_json(path):
    try:
        with path.open(encoding="utf-8") as f:
            value = json.load(f)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def as_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def same_number(a, b):
    x, y = as_float(a), as_float(b)
    return x is not None and y is not None and math.isclose(
        x, y, rel_tol=1e-9, abs_tol=1e-12
    )


def canonical_dataset(value):
    entry = DATASETS.get(str(value or "").lower())
    return entry[0] if entry else None


def find_manifest(path):
    for directory in (path, *path.parents):
        candidate = directory / "manifest.json"
        if candidate.is_file():
            return load_json(candidate), str(candidate)
    return {}, ""


def read_run_metadata(run_dir):
    config = load_json(run_dir / "config.json")
    manifest, manifest_path = find_manifest(run_dir)
    args = config.get("args")
    if not isinstance(args, dict):
        args = manifest.get("args")
    if not isinstance(args, dict):
        args = {}
    return config, manifest, manifest_path, args


def train_diagnostics(run_dir):
    path = run_dir / "train.jsonl"
    if not path.is_file():
        return {}

    latest = {}
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                # Preserve the most recent non-null diagnostic: diagnostics
                # may only be emitted at selected epochs.
                for key, value in row.items():
                    if value is not None:
                        latest[key] = value
    except OSError:
        return {}
    return latest


def make_record(raw, run_dir, source, warnings):
    config, manifest, manifest_path, args = read_run_metadata(run_dir)
    dataset = canonical_dataset(raw.get("dataset") or config.get("dataset"))
    seed = as_int(raw.get("seed"))
    if seed is None:
        seed = as_int(config.get("seed"))
    mse, mae = as_float(raw.get("mse")), as_float(raw.get("mae"))

    if dataset is None or seed is None or mse is None or mae is None:
        warnings.append(("invalid_result", str(source), "Missing dataset, seed, or finite MSE/MAE"))
        return None

    mode = str(raw.get("mode") or config.get("mode") or "").lower()
    split = raw.get("eval_split") or args.get("eval_split")
    split = str(split).lower() if split else ""

    return {
        "dataset": dataset,
        "seed": seed,
        "mode": mode,
        "mse": mse,
        "mae": mae,
        "split": split,
        "windows": as_int(raw.get("test_windows")),
        "run_dir": str(run_dir.resolve()),
        "source": str(source.resolve()),
        "args": args,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "diagnostics": train_diagnostics(run_dir),
    }


def resolve_checkpoint(value, csv_path):
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    # Relative checkpoint paths in prior reports are normally relative to
    # the working directory. Try that first, then relative to the CSV.
    candidates = [Path.cwd() / path, csv_path.parent / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def discover(root, warnings):
    """Read eval.json first, then CSV rows not already backed by eval.json."""
    root = Path(root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root does not exist: {root}")

    records = []
    eval_dirs = set()

    for path in sorted(root.rglob("eval.json")):
        raw = load_json(path)
        record = make_record(raw, path.parent, path, warnings)
        if record:
            records.append(record)
            eval_dirs.add(str(path.parent.resolve()))

    for path in sorted(root.rglob("results.csv")):
        try:
            with path.open(newline="", encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    checkpoint = resolve_checkpoint(row.get("checkpoint"), path)
                    run_dir = checkpoint.parent if checkpoint else path.parent
                    resolved = str(run_dir.resolve())

                    if resolved in eval_dirs:
                        continue

                    # If the checkpoint points outside root, the run's eval
                    # may still exist and is more informative than the CSV.
                    eval_path = run_dir / "eval.json"
                    raw = load_json(eval_path) if eval_path.is_file() else row
                    source = eval_path if eval_path.is_file() else path
                    record = make_record(raw, run_dir, source, warnings)
                    if record:
                        records.append(record)
        except (OSError, csv.Error) as exc:
            warnings.append(("csv_read_error", str(path), str(exc)))

    return records


def path_has_group(run_dir, root, dataset, group):
    try:
        parts = Path(run_dir).relative_to(Path(root).resolve()).parts
    except ValueError:
        return False
    lowered = [part.lower() for part in parts]
    # Permit jobs nested beneath the expected dataset/group directories.
    for index in range(len(lowered) - 1):
        if lowered[index] == dataset.lower() and lowered[index + 1] == group:
            return True
    return False


def accept_split(record, args, warnings):
    split = record["split"]
    if split == args.split:
        return True
    if not split and args.allow_unknown_metadata:
        warnings.append(("unknown_split", record["source"], "Included by --allow-unknown-metadata"))
        return True
    reason = f"Expected {args.split}, found {split or 'unknown'}"
    warnings.append(("excluded_split", record["source"], reason))
    return False


def validate_weight(record, expected, args, warnings):
    actual = record["args"].get("loss2_weight")
    if actual is None:
        if args.allow_unknown_metadata:
            warnings.append(("unknown_weight", record["source"], f"Included; expected {expected}"))
            return True
        warnings.append(("excluded_weight", record["source"], f"Unknown; expected {expected}"))
        return False
    # Different weights in a broad reference root are expected: filter them.
    return same_number(actual, expected)


def put(index, group, record, warnings):
    key = (record["dataset"], group, record["seed"])
    previous = index.get(key)
    if previous is None:
        index[key] = record
        return

    # A repeated CSV entry pointing to the same run is not another seed.
    if previous["run_dir"] == record["run_dir"]:
        if not (same_number(previous["mse"], record["mse"]) and
                same_number(previous["mae"], record["mae"])):
            raise RuntimeError(f"Conflicting metrics for the same run: {key}")
        return

    raise RuntimeError(
        f"Ambiguous runs for {key}:\n"
        f"  {previous['run_dir']}\n  {record['run_dir']}\n"
        "Use narrower reference roots; do not silently select one."
    )


def data_hash(record):
    manifest = record["manifest"]
    data = manifest.get("data", {})
    if not isinstance(data, dict):
        return None
    for name, entry in data.items():
        if canonical_dataset(name) == record["dataset"] and isinstance(entry, dict):
            return entry.get("sha256")
    return None


def compare_metadata(a, b, label, warnings):
    where = f"{a['dataset']}/{label}/seed={a['seed']}"
    ha, hb = data_hash(a), data_hash(b)
    if not ha or not hb:
        warnings.append(("unknown_data_hash", where, "Cannot verify dataset identity"))
    elif ha != hb:
        warnings.append(("data_hash_mismatch", where, f"{ha} != {hb}"))

    for key in COMMON_ARGS:
        # Baseline has no prior, so prior-only settings are irrelevant there.
        if "baseline" in (a.get("group"), b.get("group")) and key in {
            "prior_nhead", "prior_layers", "stat_dim", "projection_seed",
            "ridge", "pm_weight", "warmup_epochs",
            "var_encoder_weight", "var_prior_weight", "var_target_std",
        }:
            continue
        x, y = a["args"].get(key), b["args"].get(key)
        if x is None or y is None:
            warnings.append(("unknown_config", where, key))
        elif x != y:
            warnings.append(("config_mismatch", where, f"{key}: {x} != {y}"))

    # Code changes are expected for ablations. Record differences without
    # declaring them invalid; manual review is still required.
    hashes_a = a["manifest"].get("source_sha256", {})
    hashes_b = b["manifest"].get("source_sha256", {})
    if not isinstance(hashes_a, dict) or not isinstance(hashes_b, dict):
        hashes_a, hashes_b = {}, {}
    for key in (
        "src/data_loaders/data_loader.py",
        "src/data_loaders/data_class.py",
        "src/models/encoder.py",
        "src/models/utils/mask_utils.py",
    ):
        x, y = hashes_a.get(key), hashes_b.get(key)
        if not x or not y:
            warnings.append(("unknown_source_hash", where, key))
        elif x != y:
            warnings.append(("source_hash_mismatch", where, key))

    if a["windows"] is None or b["windows"] is None:
        warnings.append(("unknown_windows", where, "Window count unavailable"))
    elif a["windows"] != b["windows"]:
        warnings.append((
            "window_count_mismatch", where,
            f"{a['windows']} != {b['windows']}"
        ))


def mean(values):
    return statistics.mean(values) if values else None


def stdev(values):
    return statistics.stdev(values) if len(values) > 1 else None


def rounded(value):
    return "" if value is None else f"{value:.8g}"


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-root", required=True)
    parser.add_argument("--baseline-root", action="append", required=True)
    parser.add_argument("--anchor-root", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024, 2026])
    parser.add_argument(
        "--allow-unknown-metadata", action="store_true",
        help="Include results with unknown split or V loss2 weight; warnings remain."
    )
    args = parser.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds")
    if args.split == "test":
        print(
            "WARNING: Do not use test results to select ablations or weights.",
            file=sys.stderr,
        )

    output = Path(args.output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    warnings = []
    index = {}
    requested = set(args.seeds)

    # Baseline references.
    for root in args.baseline_root:
        for record in discover(root, warnings):
            if record["mode"] != "baseline" or record["seed"] not in requested:
                continue
            if accept_split(record, args, warnings):
                record["group"] = "baseline"
                put(index, "baseline", record, warnings)

    # V-anchor references: filter by dataset-specific weight.
    for root in args.anchor_root:
        for record in discover(root, warnings):
            if record["mode"] != "v" or record["seed"] not in requested:
                continue
            expected = DATASETS[record["dataset"].lower()][1]
            if not validate_weight(record, expected, args, warnings):
                continue
            if accept_split(record, args, warnings):
                record["group"] = "anchor"
                put(index, "anchor", record, warnings)

    # New ablations.
    ablation_root = Path(args.ablation_root).expanduser().resolve()
    for record in discover(ablation_root, warnings):
        if record["mode"] != "v" or record["seed"] not in requested:
            continue
        matched = [
            group for group in ABLATIONS
            if path_has_group(
                record["run_dir"], ablation_root, record["dataset"], group
            )
        ]
        if len(matched) != 1:
            warnings.append((
                "unrecognized_ablation_path", record["source"],
                f"Expected <dataset>/<group>; matched={matched}"
            ))
            continue
        group = matched[0]
        expected_weight = DATASETS[record["dataset"].lower()][1]
        if not validate_weight(record, expected_weight, args, warnings):
            warnings.append((
                "ablation_weight_mismatch", record["source"],
                f"Expected {expected_weight}"
            ))
            continue
        if not accept_split(record, args, warnings):
            continue

        expected_ablation, expected_loss3 = ABLATIONS[group]
        actual_ablation = record["args"].get("ablation")
        actual_loss3 = record["args"].get("loss3_weight")
        if actual_ablation != expected_ablation:
            warnings.append((
                "ablation_config_mismatch", record["source"],
                f"ablation={actual_ablation!r}, expected {expected_ablation!r}"
            ))
        if not same_number(actual_loss3, expected_loss3):
            warnings.append((
                "ablation_config_mismatch", record["source"],
                f"loss3_weight={actual_loss3!r}, expected {expected_loss3}"
            ))
        record["group"] = group
        put(index, group, record, warnings)

    groups = ["baseline", "anchor", *ABLATIONS]
    comparisons = [
        ("anchor", "baseline"),
        ("no_lag", "anchor"),
        ("no_loss3", "anchor"),
        ("shuffled_time", "anchor"),
        ("iid_prior", "anchor"),
        ("iid_prior", "no_loss3"),
    ]
    inventory = []
    pair_rows = []
    summary = []

    for dataset, weight in DATASETS.values():
        for group in groups:
            for seed in args.seeds:
                rec = index.get((dataset, group, seed))
                if rec is None:
                    warnings.append((
                        "missing_run", f"{dataset}/{group}/seed={seed}",
                        "No eligible result found"
                    ))
                    continue
                diag = rec["diagnostics"]
                inventory.append({
                    "dataset": dataset,
                    "group": group,
                    "seed": seed,
                    "mse": rec["mse"],
                    "mae": rec["mae"],
                    "eval_split": rec["split"] or "unknown",
                    "windows": rec["windows"],
                    "loss2_weight": rec["args"].get("loss2_weight", ""),
                    "loss3_weight": rec["args"].get("loss3_weight", ""),
                    "ablation": rec["args"].get("ablation", ""),
                    "epoch": diag.get("epoch", ""),
                    "loss2_mean": diag.get("loss2_mean", ""),
                    "loss_pm_mean": diag.get("loss_pm_mean", ""),
                    "loss3_mean": diag.get("loss3_mean", ""),
                    "pairs_mean_per_batch": diag.get("pairs_mean_per_batch", ""),
                    "zero_pair_batch_fraction": diag.get("zero_pair_batch_fraction", ""),
                    "grad_ratio": diag.get("grad_ratio", ""),
                    "prior_holdout": diag.get("prior_holdout", ""),
                    "prior_batch_var": diag.get("prior_batch_var", ""),
                    "prior_time_var": diag.get("prior_time_var", ""),
                    "shuffle_valid_pairs": diag.get("shuffle_valid_pairs", ""),
                    "shuffle_pair_survival_fraction": diag.get(
                        "shuffle_pair_survival_fraction", ""
                    ),
                    "shuffle_reassigned_token_fraction": diag.get(
                        "shuffle_reassigned_token_fraction", ""
                    ),
                    "run_dir": rec["run_dir"],
                    "source": rec["source"],
                    "manifest": rec["manifest_path"],
                })

        for treatment, reference in comparisons:
            paired = []
            for seed in args.seeds:
                a = index.get((dataset, treatment, seed))
                b = index.get((dataset, reference, seed))
                if a is None or b is None:
                    continue
                compare_metadata(a, b, f"{treatment}-vs-{reference}", warnings)
                paired.append((a, b))
                pair_rows.append({
                    "dataset": dataset,
                    "treatment": treatment,
                    "reference": reference,
                    "seed": seed,
                    "treatment_mse": a["mse"],
                    "reference_mse": b["mse"],
                    "delta_mse": a["mse"] - b["mse"],
                    "treatment_mae": a["mae"],
                    "reference_mae": b["mae"],
                    "delta_mae": a["mae"] - b["mae"],
                    "treatment_run_dir": a["run_dir"],
                    "reference_run_dir": b["run_dir"],
                })

            row = {
                "dataset": dataset,
                "anchor_loss2_weight": weight,
                "treatment": treatment,
                "reference": reference,
                "n_pairs": len(paired),
                "seeds": ",".join(str(a["seed"]) for a, _ in paired),
            }
            for metric in ("mse", "mae"):
                av = [a[metric] for a, _ in paired]
                bv = [b[metric] for _, b in paired]
                differences = [x - y for x, y in zip(av, bv)]
                ref_mean = mean(bv)
                treatment_mean = mean(av)
                row[f"treatment_{metric}_mean"] = rounded(treatment_mean)
                row[f"reference_{metric}_mean"] = rounded(ref_mean)
                row[f"delta_{metric}_mean"] = rounded(mean(differences))
                row[f"delta_{metric}_std"] = rounded(stdev(differences))
                row[f"relative_{metric}_pct"] = rounded(
                    100 * (treatment_mean - ref_mean) / ref_mean
                    if ref_mean is not None and ref_mean != 0 else None
                )
                row[f"{metric}_wins"] = sum(d < 0 for d in differences)
                row[f"{metric}_ties"] = sum(d == 0 for d in differences)
                row[f"{metric}_losses"] = sum(d > 0 for d in differences)
            summary.append(row)

    # Deduplicate warnings without hiding different paths or comparisons.
    warnings = sorted(set(warnings))
    output.mkdir(parents=True, exist_ok=False)

    inventory_fields = [
        "dataset", "group", "seed", "mse", "mae", "eval_split", "windows",
        "loss2_weight", "loss3_weight", "ablation", "epoch",
        "loss2_mean", "loss_pm_mean", "loss3_mean",
        "pairs_mean_per_batch", "zero_pair_batch_fraction", "grad_ratio",
        "prior_holdout", "prior_batch_var", "prior_time_var",
        "shuffle_valid_pairs", "shuffle_pair_survival_fraction",
        "shuffle_reassigned_token_fraction", "run_dir", "source", "manifest",
    ]
    pair_fields = [
        "dataset", "treatment", "reference", "seed",
        "treatment_mse", "reference_mse", "delta_mse",
        "treatment_mae", "reference_mae", "delta_mae",
        "treatment_run_dir", "reference_run_dir",
    ]
    summary_fields = ["dataset", "anchor_loss2_weight", "treatment", "reference", "n_pairs", "seeds"]
    for metric in ("mse", "mae"):
        summary_fields.extend([
            f"treatment_{metric}_mean", f"reference_{metric}_mean",
            f"delta_{metric}_mean", f"delta_{metric}_std",
            f"relative_{metric}_pct", f"{metric}_wins",
            f"{metric}_ties", f"{metric}_losses",
        ])

    write_csv(output / "inventory.csv", inventory_fields, inventory)
    write_csv(output / "paired_seeds.csv", pair_fields, pair_rows)
    write_csv(output / "paired_summary.csv", summary_fields, summary)
    write_csv(
        output / "warnings.csv", ["type", "location", "detail"],
        [{"type": t, "location": loc, "detail": detail} for t, loc, detail in warnings],
    )

    lines = [
        "# 关键消融分析",
        "",
        f"- 评估划分：`{args.split}`；请求种子：`{args.seeds}`。",
        "- 所有均值均只使用对应比较中**双方成功且匹配的种子**。",
        "- 差值 = 实验组 − 对照组；负值表示实验组误差更低。",
        "- 相对变化 = 配对实验组均值 / 配对对照组均值 − 1。",
        "- 标准差为配对差值的样本标准差；少于两个配对时留空。",
        "- 相等是浮点数精确相等，不代表统计意义上的等效。",
        "- 结果是探索性的；先检查 warnings.csv，再解释比较结果。",
        "",
        "| 数据集 | 实验组 | 对照组 | 配对种子 | ΔMSE | MSE变化% | MSE胜/平/负 | ΔMAE | MAE变化% |",
        "|---|---|---|---|---:|---:|---|---:|---:|",
    ]
    for row in summary:
        wins = f"{row['mse_wins']}/{row['mse_ties']}/{row['mse_losses']}"
        lines.append(
            f"| {row['dataset']} | {row['treatment']} | {row['reference']} | "
            f"{row['seeds'] or '无'} | {row['delta_mse_mean'] or '—'} | "
            f"{row['relative_mse_pct'] or '—'} | {wins} | "
            f"{row['delta_mae_mean'] or '—'} | "
            f"{row['relative_mae_pct'] or '—'} |"
        )

    counts = {}
    for kind, _, _ in warnings:
        counts[kind] = counts.get(kind, 0) + 1
    lines += [
        "",
        "## 警告统计",
        "",
    ]
    if counts:
        for kind, count in sorted(counts.items()):
            lines.append(f"- `{kind}`：{count}")
    else:
        lines.append("- 无自动检查警告；这仍不等于已验证所有实验条件一致。")

    lines += [
        "",
        "## 解读提醒",
        "",
        "- `no_lag` 删除 c00 和 c01，并改变损失项总尺度。",
        "- `shuffled_time` 可能同时改变 c00 和 c01；检查有效对数和关系保留比例。",
        "- `no_loss3` 不等于 prior 本身没有时间结构。",
        "- `iid_prior` 与 `no_loss3` 是 prior 整体设计对照，不是等参数量单因素对照。",
        "- 日志诊断取最后一次非空记录，未必与最后一个 epoch 同步。",
        "- 缺失配置或哈希意味着无法核实可比性；代码差异还需人工检查。",
        "- 验证集结果不能直接称为最终测试集结论。",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved analysis to: {output}")
    print(f"Eligible runs: {len(inventory)}; paired rows: {len(pair_rows)}")
    print(f"Warnings: {len(warnings)}; inspect {output / 'warnings.csv'}")
    if not inventory:
        print("ERROR: No eligible runs found. Check roots and metadata.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())