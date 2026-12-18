#!/usr/bin/env python3
"""Run a validation-only, dataset-specific TS-JEPA sweep.

Requires:
  - phase1_parallel.py from the user;
  - phase1_experiment.py with main() iterating over args.modes;
  - data/<dataset>/<dataset>.csv.

Each configuration is run sequentially; within a configuration, the
existing parallel controller distributes seeds across GPUs.

This script starts a new output directory. It does not resume, reuse
old checkpoints, or change loader code.
"""

import argparse
import ast
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARALLEL = ROOT / "phase1_parallel.py"
CHILD = ROOT / "phase1_experiment.py"

# Each tuple is (configuration name, mode, loss2_weight).
# Baseline's loss2 weight is recorded but not used by baseline training.
PLAN = {
    "weather": [
        ("baseline", "baseline", 1.0),
        ("v0", "v", 1.0),
    ],
    "ETTh1": [
        ("baseline", "baseline", 1.0),
        ("v0", "v", 1.0),
        ("loss2_0p01", "v", 0.01),
    ],
    "ETTm1": [
        ("baseline", "baseline", 1.0),
        ("v0", "v", 1.0),
        ("loss2_0p003", "v", 0.003),
        ("loss2_0p01", "v", 0.01),
        ("loss2_0p03", "v", 0.03),
    ],
    "ETTh2": [
        ("baseline", "baseline", 1.0),
        ("v0", "v", 1.0),
        ("loss2_0p01", "v", 0.01),
    ],
    "ETTm2": [
        ("baseline", "baseline", 1.0),
        ("v0", "v", 1.0),
        ("loss2_0p01", "v", 0.01),
    ],
}

DEFAULT_SEEDS = [123, 2024, 2025, 2026, 2027]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--datasets", nargs="+", choices=list(PLAN), default=list(PLAN)
    )
    parser.add_argument(
        "--smoke", action="store_true",
        help="Run one seed and one epoch per configuration; do not compare scores.",
    )
    parser.add_argument(
        "--confirmed-loader", action="store_true",
        help="Acknowledge manual verification of train-only normalization and splits.",
    )
    return parser.parse_args()


def verify_modes_loop():
    """Fail closed if main() does not iterate mode over args.modes."""
    tree = ast.parse(CHILD.read_text(encoding="utf-8"), filename=str(CHILD))
    mains = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "main"
    ]
    if len(mains) != 1:
        raise RuntimeError("Expected exactly one main() in phase1_experiment.py")

    loops = [
        node for node in ast.walk(mains[0])
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "mode"
    ]

    valid = (
        len(loops) == 1
        and isinstance(loops[0].iter, ast.Attribute)
        and isinstance(loops[0].iter.value, ast.Name)
        and loops[0].iter.value.id == "args"
        and loops[0].iter.attr == "modes"
    )
    if not valid:
        raise RuntimeError(
            "main() must contain exactly one 'for mode in args.modes:' loop. "
            "Fix the hard-coded training loop before running."
        )


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_results(group_dir, dataset, config, mode, weight, seeds):
    """Validate expected result identities and per-run eval/config metadata."""
    result_path = group_dir / "results_all.csv"
    if not result_path.is_file():
        raise RuntimeError(f"Missing results file: {result_path}")

    with result_path.open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))

    expected = {(dataset, seed, mode) for seed in seeds}
    seen = set()
    records = []

    for row in raw:
        key = (row["dataset"], int(row["seed"]), row["mode"])
        if key in seen or key not in expected:
            raise RuntimeError(f"{result_path}: duplicate or unexpected row {key}")
        seen.add(key)

        mse = float(row["mse"])
        mae = float(row["mae"])
        if not math.isfinite(mse) or not math.isfinite(mae):
            raise RuntimeError(f"{result_path}: non-finite metric for {key}")

        run_dir = (
            group_dir / "jobs" / f"{dataset}_seed{key[1]}"
            / dataset / f"seed_{key[1]}" / mode
        )
        eval_path = run_dir / "eval.json"
        config_path = run_dir / "config.json"

        with eval_path.open(encoding="utf-8") as f:
            evaluation = json.load(f)
        with config_path.open(encoding="utf-8") as f:
            run_config = json.load(f)

        cfg = run_config["args"]
        if evaluation.get("eval_split") != "val" or cfg.get("eval_split") != "val":
            raise RuntimeError(f"{run_dir}: expected val evaluation")
        if cfg.get("modes") != [mode]:
            raise RuntimeError(f"{run_dir}: unexpected modes: {cfg.get('modes')}")
        if not math.isclose(float(cfg["loss2_weight"]), weight):
            raise RuntimeError(f"{run_dir}: unexpected loss2_weight")
        if float(cfg["var_encoder_weight"]) != 0 or float(cfg["var_prior_weight"]) != 0:
            raise RuntimeError(f"{run_dir}: variance constraint unexpectedly enabled")

        for metric, value in (("mse", mse), ("mae", mae)):
            if not math.isclose(
                float(evaluation[metric]), value, rel_tol=1e-7, abs_tol=1e-12
            ):
                raise RuntimeError(f"{run_dir}: {metric} differs from eval.json")

        records.append({
            "dataset": dataset,
            "config": config,
            "mode": mode,
            "loss2_weight": weight,
            "seed": key[1],
            "mse": mse,
            "mae": mae,
            "eval_split": "val",
            "eval_seed": evaluation.get("eval_seed"),
            "windows": row.get("test_windows", ""),
            "checkpoint": row.get("checkpoint", ""),
            "run_dir": str(run_dir),
        })

    if seen != expected:
        raise RuntimeError(f"{result_path}: missing results: {sorted(expected - seen)}")

    failure_path = group_dir / "failures_all.json"
    if not failure_path.is_file():
        raise RuntimeError(f"Missing failure report: {failure_path}")
    failures = json.loads(failure_path.read_text(encoding="utf-8"))
    if failures:
        raise RuntimeError(f"{failure_path}: contains {len(failures)} failure(s)")
    return records


def build_pairs(records):
    index = {(r["dataset"], r["seed"], r["config"]): r for r in records}
    rows = []
    for r in records:
        if r["mode"] != "v":
            continue
        refs = ["baseline"] + ([] if r["config"] == "v0" else ["v0"])
        for ref_name in refs:
            ref = index.get((r["dataset"], r["seed"], ref_name))
            if ref is None:
                continue
            row = {
                "dataset": r["dataset"],
                "seed": r["seed"],
                "config": r["config"],
                "loss2_weight": r["loss2_weight"],
                "reference": ref_name,
            }
            for metric in ("mse", "mae"):
                current, reference = r[metric], ref[metric]
                row[f"{metric}_current"] = current
                row[f"{metric}_reference"] = reference
                row[f"{metric}_diff"] = current - reference
                row[f"{metric}_relative_pct"] = (
                    100 * (current - reference) / reference
                    if reference != 0 else ""
                )
            rows.append(row)
    return rows


def save_summary(output, records, group_status):
    metrics_fields = [
        "dataset", "config", "mode", "loss2_weight", "seed", "mse", "mae",
        "eval_split", "eval_seed", "windows", "checkpoint", "run_dir",
    ]
    pair_fields = [
        "dataset", "seed", "config", "loss2_weight", "reference",
        "mse_current", "mse_reference", "mse_diff", "mse_relative_pct",
        "mae_current", "mae_reference", "mae_diff", "mae_relative_pct",
    ]
    write_csv(output / "all_metrics.csv", records, metrics_fields)
    write_csv(output / "paired_differences.csv", build_pairs(records), pair_fields)
    (output / "groups.json").write_text(
        json.dumps(group_status, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    args = parse_args()
    if len(set(args.gpus)) != len(args.gpus):
        raise SystemExit("GPU IDs must be unique.")
    if len(set(args.datasets)) != len(args.datasets):
        raise SystemExit("Datasets must be unique.")
    if len(set(args.seeds)) != len(args.seeds) or 42 in args.seeds:
        raise SystemExit("Seeds must be unique and must not include 42.")
    if not args.confirmed_loader:
        raise SystemExit(
            "Inspect both loaders' normalization/splits, then pass "
            "--confirmed-loader. This flag is an acknowledgement, not a test."
        )
    for path in (PARALLEL, CHILD):
        if not path.is_file():
            raise SystemExit(f"Missing script: {path}")
    verify_modes_loop()
    for dataset in args.datasets:
        path = ROOT / "data" / dataset / f"{dataset}.csv"
        if not path.is_file():
            raise SystemExit(f"Missing dataset: {path}")

    # Smoke uses one selected seed and tiny training; never mix with full results.
    seeds = args.seeds[:1] if args.smoke else args.seeds
    epochs = 1 if args.smoke else 5001
    eval_epochs = 1 if args.smoke else 500

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "command": sys.argv,
        "datasets": args.datasets,
        "seeds": seeds,
        "smoke": args.smoke,
        "epochs": epochs,
        "eval_epochs": eval_epochs,
        "plan": {d: PLAN[d] for d in args.datasets},
        "note": (
            "Validation only. Normalization is a manual acknowledgement, "
            "not independently verified by this scheduler."
        ),
    }
    (output / "sweep_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    records = []
    statuses = []
    save_summary(output, records, statuses)

    for dataset in args.datasets:
        for config, mode, weight in PLAN[dataset]:
            group_dir = output / "groups" / dataset / config
            group_dir.parent.mkdir(parents=True, exist_ok=True)
            log_path = output / f"{dataset}__{config}.log"

            command = [
                sys.executable, "-u", str(PARALLEL),
                "--gpus", *args.gpus,
                "--datasets", dataset,
                "--seeds", *(str(seed) for seed in seeds),
                "--output", str(group_dir),
                "--",
                "--modes", mode,
                "--eval-split", "val",
                "--epochs", str(epochs),
                "--eval-epochs", str(eval_epochs),
                "--batch-size", "32",
                "--pretrain-lr", "1e-5",
                "--eval-lr", "1e-4",
                "--loss2-weight", str(weight),
                "--pm-weight", "1.0",
                "--loss3-weight", "0.01",
                "--warmup-epochs", "5",
                "--var-encoder-weight", "0",
                "--var-prior-weight", "0",
                "--var-target-std", "0.1",
                "--diag-every", "1000",
                "--print-every", "1000",
            ]
            print(f"[GROUP START] {dataset}/{config} -> {log_path}", flush=True)
            status = {
                "dataset": dataset, "config": config, "mode": mode,
                "loss2_weight": weight, "command": command, "log": str(log_path),
            }
            try:
                with log_path.open("w", encoding="utf-8") as log:
                    result = subprocess.run(
                        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                        check=False,
                    )
                status["returncode"] = result.returncode
                if result.returncode != 0:
                    raise RuntimeError(f"Controller exited with code {result.returncode}")
                group_records = read_results(
                    group_dir, dataset, config, mode, weight, seeds
                )
                records.extend(group_records)
                status["status"] = "success"
            except Exception as exc:
                status["status"] = "failed"
                status["error"] = repr(exc)

            statuses.append(status)
            save_summary(output, records, statuses)
            print(
                f"[GROUP END] {dataset}/{config}: {status['status']}",
                flush=True,
            )

            # Fail fast so later results are not mistaken for a complete sweep.
            if status["status"] != "success":
                print(f"Inspect {log_path} and groups.json", file=sys.stderr)
                return 1

    print(f"Completed. Results: {output}", flush=True)
    if args.smoke:
        print("SMOKE TEST ONLY: these metrics are not for model comparison.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())