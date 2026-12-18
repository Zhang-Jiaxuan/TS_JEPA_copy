#!/usr/bin/env python3
"""
Analyze existing TS-JEPA ablation runs without loading checkpoints.

Expected layout:
  <root>/<experiment>/results_all.csv
  <root>/<experiment>/jobs/.../<dataset>/seed_<seed>/<mode>/
      config.json
      eval.json
      train.jsonl

Only paired dataset/seed results are compared.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


METRICS = ("mse", "mae")

DIAG_FIELDS = (
    "loss1_mean",
    "loss2_mean",
    "loss_pm_mean",
    "loss3_mean",
    "prior_holdout",
    "grad_loss1",
    "grad_loss2_weighted",
    "grad_ratio",
    "grad_cosine",
    "online_slot_batch_var",
    "prior_batch_var",
    "prior_time_var",
    "var_encoder_mean",
    "var_prior_mean",
    "grad_var_encoder_ratio",
    "pairs_mean_per_batch",
    "zero_pair_batch_fraction",
)

CONFIG_FIELDS = (
    "epochs",
    "eval_epochs",
    "batch_size",
    "pretrain_lr",
    "eval_lr",
    "mask_ratio",
    "ratio_patches",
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
    "loss2_weight",
    "pm_weight",
    "loss3_weight",
    "warmup_epochs",
    "var_encoder_weight",
    "var_prior_weight",
    "var_target_std",
    "eval_split",
)

# These may legitimately differ between ablations, but are reported.
ABLATION_FIELDS = {
    "loss2_weight",
    "pm_weight",
    "var_encoder_weight",
    "var_prior_weight",
    "var_target_std",
}

SOURCE_FILES = (
    "phase1_experiment.py",
    "src/models/koopman_prior.py",
    "src/models/encoder.py",
    "src/models/predictor.py",
    "src/models/decoder.py",
    "src/models/utils/mask_utils.py",
    "src/data_loaders/data_loader.py",
    "src/data_loaders/data_class.py",
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Analyze existing phase1_parallel ablation results."
    )
    p.add_argument(
        "--root", default="runs",
        help="Directory containing ablation experiment directories.",
    )
    p.add_argument(
        "--pattern", default="ablation_val_lr_1e-5*",
        help="Glob pattern for experiment directories under --root.",
    )
    p.add_argument(
        "--ref", default=None,
        help=(
            "V0/reference directory name or path. "
            "If omitted, try names ending in _v0."
        ),
    )
    p.add_argument(
        "--output", default="runs/ablation_analysis",
        help="New output directory; must not already exist.",
    )
    p.add_argument(
        "--epochs", nargs="+", type=int, default=[0, 1000, 2500, 5000],
        help="Target epochs for nearest recorded diagnostic rows.",
    )
    return p.parse_args()


def read_json(path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return rows


def as_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def fmt(value, digits=6):
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def mean_std(values):
    values = [v for v in values if v is not None]
    if not values:
        return "N/A"
    if len(values) == 1:
        return f"{values[0]:.6g} (n=1)"
    return (
        f"{statistics.mean(values):.6g} ± "
        f"{statistics.stdev(values):.6g} (n={len(values)})"
    )


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_run_dir(exp_dir, row):
    """
    Prefer a checkpoint path inside this experiment. If the CSV contains an
    old absolute path, locate the run by dataset/seed/mode instead.
    """
    checkpoint = row.get("checkpoint", "")
    if checkpoint:
        cp = Path(checkpoint).expanduser()
        if not cp.is_absolute():
            cp = exp_dir / cp
        if cp.is_file():
            try:
                cp.resolve().relative_to(exp_dir.resolve())
                return cp.parent
            except ValueError:
                pass

    dataset = row["dataset"]
    seed = str(row["seed"])
    mode = row["mode"]

    candidates = list(
        exp_dir.glob(f"jobs/*/{dataset}/seed_{seed}/{mode}")
    )
    candidates += list(
        exp_dir.glob(f"{dataset}/seed_{seed}/{mode}")
    )

    # Deduplicate paths in case multiple patterns resolve to the same place.
    unique = {p.resolve(): p for p in candidates if p.is_dir()}
    if len(unique) == 1:
        return next(iter(unique.values()))
    return None


def find_manifest(run_dir, exp_dir):
    if run_dir is None:
        return None

    current = run_dir
    boundary = exp_dir.resolve()

    while True:
        path = current / "manifest.json"
        if path.is_file():
            return read_json(path)
        if current.resolve() == boundary:
            break
        if current.parent == current:
            break
        current = current.parent

    return None


def source_hashes(run_dir, exp_dir, manifest):
    hashes = {}

    if manifest:
        recorded = manifest.get("source_sha256") or {}
        for name in SOURCE_FILES:
            if name in recorded:
                hashes[name] = recorded[name]

    # Fallback: hash a copied snapshot if a manifest is unavailable.
    if run_dir is not None:
        current = run_dir
        while True:
            snapshot = current / "code_snapshot"
            if snapshot.is_dir():
                for name in SOURCE_FILES:
                    path = snapshot / name
                    if name not in hashes and path.is_file():
                        hashes[name] = sha256_file(path)
                break
            if current.resolve() == exp_dir.resolve():
                break
            if current.parent == current:
                break
            current = current.parent

    return hashes


def data_hash(manifest, dataset):
    if not manifest:
        return None
    entry = (manifest.get("data") or {}).get(dataset) or {}
    return entry.get("sha256")


def extract_eval_split(config_args, eval_json):
    """
    Do not infer val/test from directory names or the 'test_windows' field.
    """
    values = []
    for source, value in (
        ("config", config_args.get("eval_split")),
        ("eval.json", (eval_json or {}).get("eval_split")),
    ):
        if value is not None:
            values.append((source, str(value)))

    distinct = {v for _, v in values}
    if len(distinct) > 1:
        return "CONFLICT", values
    if len(distinct) == 1:
        return next(iter(distinct)), values
    return "UNKNOWN", values


def load_experiment(exp_dir, warnings):
    result_path = exp_dir / "results_all.csv"
    if not result_path.is_file():
        warnings.append(f"{exp_dir}: missing results_all.csv; skipped.")
        return []

    with result_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    records = []
    seen = set()

    for row in rows:
        for key in ("dataset", "mode", "seed", "mse", "mae"):
            if key not in row:
                raise ValueError(f"{result_path}: missing CSV column {key}")

        dataset = row["dataset"]
        mode = row["mode"].lower()
        try:
            seed = int(row["seed"])
        except ValueError as exc:
            raise ValueError(f"{result_path}: invalid seed: {row['seed']}") from exc

        key = (dataset, seed, mode)
        if key in seen:
            raise ValueError(f"{result_path}: duplicate result {key}")
        seen.add(key)

        run_dir = find_run_dir(exp_dir, row)
        if run_dir is None:
            warnings.append(
                f"{exp_dir.name}/{dataset}/seed_{seed}/{mode}: "
                "could not uniquely locate run directory."
            )

        config = read_json(run_dir / "config.json") if run_dir else None
        eval_json = read_json(run_dir / "eval.json") if run_dir else None
        manifest = find_manifest(run_dir, exp_dir)
        cfg_args = (config or {}).get("args") or {}
        if not cfg_args and manifest:
            cfg_args = manifest.get("args") or {}

        split, split_sources = extract_eval_split(cfg_args, eval_json)
        if split in ("UNKNOWN", "CONFLICT"):
            warnings.append(
                f"{exp_dir.name}/{dataset}/seed_{seed}/{mode}: "
                f"eval split is {split}; sources={split_sources}."
            )

        mse = as_float(row.get("mse"))
        mae = as_float(row.get("mae"))
        if mse is None or mae is None:
            warnings.append(
                f"{exp_dir.name}/{dataset}/seed_{seed}/{mode}: "
                "non-finite or missing metric."
            )

        if eval_json:
            for metric, csv_value in (("mse", mse), ("mae", mae)):
                ev = as_float(eval_json.get(metric))
                if csv_value is not None and ev is not None:
                    if not math.isclose(csv_value, ev, rel_tol=1e-7, abs_tol=1e-12):
                        warnings.append(
                            f"{exp_dir.name}/{dataset}/seed_{seed}/{mode}: "
                            f"{metric} differs between CSV and eval.json."
                        )

        records.append({
            "experiment": exp_dir.name,
            "experiment_path": str(exp_dir),
            "dataset": dataset,
            "seed": seed,
            "mode": mode,
            "mse": mse,
            "mae": mae,
            "windows": row.get("test_windows", ""),
            "eval_split": split,
            "normalization_note": (eval_json or {}).get("normalization", "UNKNOWN"),
            "eval_seed": (eval_json or {}).get("eval_seed"),
            "run_dir": str(run_dir) if run_dir else "",
            "checkpoint": row.get("checkpoint", ""),
            "args": cfg_args,
            "source_hashes": source_hashes(run_dir, exp_dir, manifest),
            "data_sha256": data_hash(manifest, dataset),
        })

    return records


def choose_reference(exp_dirs, requested):
    if requested:
        requested_path = Path(requested)
        matches = [
            p for p in exp_dirs
            if p.name == requested or p.resolve() == requested_path.resolve()
        ]
    else:
        matches = [
            p for p in exp_dirs
            if p.name.lower().endswith("_v0")
        ]

    if len(matches) != 1:
        names = "\n  ".join(p.name for p in exp_dirs)
        raise SystemExit(
            "Could not uniquely identify the V0 directory. "
            "Use --ref with its exact directory name.\n"
            f"Discovered directories:\n  {names}"
        )
    return matches[0].name


def compare_metadata(current, reference, warnings, label):
    """Flag differences; matching recorded metadata is not proof of equivalence."""
    for field in CONFIG_FIELDS:
        if field in ABLATION_FIELDS:
            continue
        a = current["args"].get(field)
        b = reference["args"].get(field)
        if a is None or b is None:
            continue
        if a != b:
            warnings.append(f"{label}: non-ablation arg {field}: {a!r} vs {b!r}")

    if current["eval_split"] != reference["eval_split"]:
        warnings.append(
            f"{label}: eval split differs: "
            f"{current['eval_split']} vs {reference['eval_split']}."
        )

    if (
        current["eval_seed"] is not None
        and reference["eval_seed"] is not None
        and current["eval_seed"] != reference["eval_seed"]
    ):
        warnings.append(
            f"{label}: eval_seed differs: "
            f"{current['eval_seed']} vs {reference['eval_seed']}."
        )

    a_hash = current["data_sha256"]
    b_hash = reference["data_sha256"]
    if a_hash and b_hash and a_hash != b_hash:
        warnings.append(f"{label}: dataset SHA-256 differs.")

    for name in SOURCE_FILES:
        a = current["source_hashes"].get(name)
        b = reference["source_hashes"].get(name)
        if a and b and a != b:
            warnings.append(f"{label}: source SHA-256 differs: {name}.")


def make_pairs(records, reference_name, warnings):
    index = {
        (r["experiment"], r["dataset"], r["seed"], r["mode"]): r
        for r in records
    }
    pairs = []

    for current in records:
        if current["mode"] != "v":
            continue

        exp = current["experiment"]
        dataset = current["dataset"]
        seed = current["seed"]

        comparisons = [
            (
                "V_vs_same_directory_baseline",
                index.get((exp, dataset, seed, "baseline")),
            ),
        ]

        if exp != reference_name:
            comparisons.append((
                "V_vs_V0",
                index.get((reference_name, dataset, seed, "v")),
            ))

        for comparison, ref in comparisons:
            label = f"{exp}/{dataset}/seed_{seed}/{comparison}"
            if ref is None:
                warnings.append(f"{label}: matching reference missing; skipped.")
                continue

            compare_metadata(current, ref, warnings, label)
            row = {
                "experiment": exp,
                "dataset": dataset,
                "seed": seed,
                "comparison": comparison,
                "reference_experiment": ref["experiment"],
                "reference_mode": ref["mode"],
                "eval_split": current["eval_split"],
                "reference_eval_split": ref["eval_split"],
            }

            for metric in METRICS:
                value = current[metric]
                ref_value = ref[metric]
                row[f"{metric}_v"] = value
                row[f"{metric}_reference"] = ref_value
                if value is None or ref_value is None:
                    row[f"{metric}_difference"] = None
                    row[f"{metric}_relative_pct"] = None
                else:
                    diff = value - ref_value
                    row[f"{metric}_difference"] = diff
                    row[f"{metric}_relative_pct"] = (
                        100.0 * diff / ref_value if ref_value != 0 else None
                    )
            pairs.append(row)

    return pairs


def make_diagnostics(records, target_epochs, warnings):
    output = []

    for r in records:
        if r["mode"] != "v" or not r["run_dir"]:
            continue
        path = Path(r["run_dir"]) / "train.jsonl"
        rows = read_jsonl(path)

        # Training logs can contain epoch-only rows; require an actual
        # diagnostic field rather than assuming every row has diagnostics.
        candidates = [
            x for x in rows
            if isinstance(x.get("epoch"), int)
            and any(x.get(k) is not None for k in (
                "grad_ratio", "prior_holdout",
                "online_slot_batch_var", "prior_batch_var",
            ))
        ]

        if not candidates:
            warnings.append(f"{path}: no diagnostic rows found.")
            continue

        for target in target_epochs:
            chosen = min(
                candidates,
                key=lambda x: (abs(x["epoch"] - target), x["epoch"]),
            )
            row = {
                "experiment": r["experiment"],
                "dataset": r["dataset"],
                "seed": r["seed"],
                "requested_epoch": target,
                "actual_epoch": chosen["epoch"],
                "run_dir": r["run_dir"],
            }
            for field in DIAG_FIELDS:
                row[field] = chosen.get(field)
            output.append(row)

    return output


def safe_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def build_report(records, pairs, diagnostics, warnings, reference_name):
    lines = [
        "# 消融实验分析",
        "",
        f"- V0 参考目录：`{reference_name}`",
        f"- 结果记录数：{len(records)}",
        f"- 成功形成的配对数：{len(pairs)}",
        "",
        "> 数值差值均为当前 V 减参考值；负数表示当前 V 误差更低。",
        "> 验证集/测试集及归一化不能仅根据目录名或窗口字段判断。",
        "",
        "## 1. 每个实验的结果",
        "",
        "| 实验 | 数据集 | 模式 | MSE | MAE | 评估划分 |",
        "|---|---|---|---:|---:|---|",
    ]

    grouped = defaultdict(list)
    for r in records:
        grouped[(r["experiment"], r["dataset"], r["mode"])].append(r)

    for (exp, dataset, mode), group in sorted(grouped.items()):
        splits = sorted({x["eval_split"] for x in group})
        lines.append(
            f"| {safe_cell(exp)} | {safe_cell(dataset)} | {mode} | "
            f"{mean_std([x['mse'] for x in group])} | "
            f"{mean_std([x['mae'] for x in group])} | "
            f"{safe_cell(', '.join(splits))} |"
        )

    lines += [
        "",
        "## 2. 按种子配对的差值",
        "",
        "`V_vs_same_directory_baseline` 只使用同一实验目录内的 baseline；"
        "如果不存在，不自动替换为其他目录的 baseline。",
        "",
        "| 实验 | 数据集 | 比较 | MSE 差值 | MAE 差值 |",
        "|---|---|---|---:|---:|",
    ]

    pair_groups = defaultdict(list)
    for row in pairs:
        pair_groups[(row["experiment"], row["dataset"], row["comparison"])].append(row)

    for (exp, dataset, comparison), group in sorted(pair_groups.items()):
        lines.append(
            f"| {safe_cell(exp)} | {safe_cell(dataset)} | {comparison} | "
            f"{mean_std([x['mse_difference'] for x in group])} | "
            f"{mean_std([x['mae_difference'] for x in group])} |"
        )

    lines += [
        "",
        "逐种子绝对值、差值和相对百分比见 `paired_differences.csv`。"
        "相对百分比是逐种子计算，不等同于均值之比。",
        "",
        "## 3. 配置与协议记录",
        "",
        "完整逐运行参数见 `run_metadata.csv`。以下为每个实验检测到的"
        "消融参数与评估划分；`UNKNOWN` 表示记录不足，不能据此判断。",
        "",
        "| 实验 | 模式 | loss2 | pm | encoder var | prior var | eval split |",
        "|---|---|---:|---:|---:|---:|---|",
    ]

    config_groups = defaultdict(list)
    for r in records:
        config_groups[(r["experiment"], r["mode"])].append(r)

    def distinct(group, key):
        values = {str(x["args"].get(key, "UNKNOWN")) for x in group}
        return ", ".join(sorted(values))

    for (exp, mode), group in sorted(config_groups.items()):
        splits = ", ".join(sorted({x["eval_split"] for x in group}))
        lines.append(
            f"| {safe_cell(exp)} | {mode} | "
            f"{safe_cell(distinct(group, 'loss2_weight'))} | "
            f"{safe_cell(distinct(group, 'pm_weight'))} | "
            f"{safe_cell(distinct(group, 'var_encoder_weight'))} | "
            f"{safe_cell(distinct(group, 'var_prior_weight'))} | "
            f"{safe_cell(splits)} |"
        )

    lines += [
        "",
        "## 4. 训练诊断",
        "",
        f"已提取 {len(diagnostics)} 条接近目标 epoch 的 V 版诊断记录，"
        "详见 `diagnostics.csv`。",
        "",
        "- `requested_epoch` 是目标；`actual_epoch` 是实际最近的记录。",
        "- 多个目标可能选中同一条记录。",
        "- 部分指标来自单个诊断 batch，不能当作全数据集统计。",
        "- `prior_holdout` 的定义以实际代码快照为准。",
        "",
        "## 5. 核查与警告",
        "",
        "脚本会检查已记录参数、评估划分及部分源码/数据哈希；"
        "**没有警告不证明归一化、划分或实验配置一定正确**。",
        "",
    ]

    unique_warnings = sorted(set(warnings))
    if unique_warnings:
        lines.extend(f"- {safe_cell(w)}" for w in unique_warnings)
    else:
        lines.append("- 未检测到上述规则覆盖范围内的警告。")

    lines += [
        "",
        "## 6. 使用结果时的注意事项",
        "",
        "- 两个种子只适合初筛；不要把预测窗口数当成独立训练种子数。",
        "- 只有确认使用验证集后，才适合据此选择配置。",
        "- 已查看过的测试集不应再次视为完全独立的最终检验。",
        "- 优于 baseline 不等于某项消融优于 V0，更不直接证明动力学机制。",
        "- 相同配置和哈希也不能排除未记录的环境或实现差异。",
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    root = Path(args.root).expanduser()
    if not root.is_dir():
        raise SystemExit(f"Root directory does not exist: {root}")

    exp_dirs = sorted(
        p for p in root.glob(args.pattern)
        if p.is_dir() and (p / "results_all.csv").is_file()
    )
    if not exp_dirs:
        raise SystemExit(
            f"No directories with results_all.csv matched: "
            f"{root}/{args.pattern}"
        )

    reference_name = choose_reference(exp_dirs, args.ref)
    warnings = []
    records = []

    for exp_dir in exp_dirs:
        records.extend(load_experiment(exp_dir, warnings))

    if not any(
        r["experiment"] == reference_name and r["mode"] == "v"
        for r in records
    ):
        raise SystemExit(f"Reference directory {reference_name} has no V results.")

    pairs = make_pairs(records, reference_name, warnings)
    diagnostics = make_diagnostics(records, args.epochs, warnings)

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=False)

    metrics_fields = (
        "experiment", "dataset", "seed", "mode", "mse", "mae",
        "windows", "eval_split", "eval_seed", "normalization_note",
        "run_dir", "checkpoint",
    )
    write_csv(output / "all_metrics.csv", records, metrics_fields)

    pair_fields = (
        "experiment", "dataset", "seed", "comparison",
        "reference_experiment", "reference_mode",
        "eval_split", "reference_eval_split",
        "mse_v", "mse_reference", "mse_difference", "mse_relative_pct",
        "mae_v", "mae_reference", "mae_difference", "mae_relative_pct",
    )
    write_csv(output / "paired_differences.csv", pairs, pair_fields)

    diag_fields = (
        "experiment", "dataset", "seed", "requested_epoch",
        "actual_epoch", *DIAG_FIELDS, "run_dir",
    )
    write_csv(output / "diagnostics.csv", diagnostics, diag_fields)

    metadata_rows = []
    for r in records:
        row = {
            "experiment": r["experiment"],
            "dataset": r["dataset"],
            "seed": r["seed"],
            "mode": r["mode"],
            "eval_split_recorded": r["eval_split"],
            "eval_seed": r["eval_seed"],
            "normalization_note": r["normalization_note"],
            "data_sha256": r["data_sha256"],
            "run_dir": r["run_dir"],
        }
        for key in CONFIG_FIELDS:
            row[key] = r["args"].get(key)
        for name in SOURCE_FILES:
            row[f"sha256:{name}"] = r["source_hashes"].get(name)
        metadata_rows.append(row)

    metadata_fields = (
        "experiment", "dataset", "seed", "mode",
        "eval_split_recorded", "eval_seed", "normalization_note",
        "data_sha256", *CONFIG_FIELDS,
        *(f"sha256:{name}" for name in SOURCE_FILES),
        "run_dir",
    )
    write_csv(output / "run_metadata.csv", metadata_rows, metadata_fields)

    report = build_report(
        records, pairs, diagnostics, warnings, reference_name
    )
    (output / "analysis.md").write_text(report, encoding="utf-8")

    print(f"Reference V0: {reference_name}")
    print(f"Experiments: {len(exp_dirs)}")
    print(f"Result rows: {len(records)}")
    print(f"Paired comparisons: {len(pairs)}")
    print(f"Diagnostic rows: {len(diagnostics)}")
    print(f"Warnings: {len(set(warnings))}")
    print(f"Outputs: {output.resolve()}")


if __name__ == "__main__":
    main()