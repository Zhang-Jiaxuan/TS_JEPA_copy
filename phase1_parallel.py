"""
Run independent phase1_experiment.py jobs on separate GPUs.

Each job is one dataset + one seed. The child script runs baseline
and V sequentially. One worker launches at most one child per GPU.

Run from the repository root. This script creates a new output
directory and does not resume or overwrite a previous run.
"""

import argparse
import csv
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CHILD = ROOT / "phase1_experiment.py"


def format_mean_std(values):
    if not values:
        return "N/A"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.6f} ± {std:.6f} (n={len(values)})"


def make_report(output_dir, datasets, job_records):
    """Rebuild the combined report after each job completes."""
    rows = []
    failures = []

    for record in job_records:
        job_dir = Path(record["job_dir"])
        results_file = job_dir / "results.csv"
        failure_file = job_dir / "failures.json"

        if results_file.exists():
            with results_file.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        rows.append({
                            "dataset": row["dataset"],
                            "mode": row["mode"],
                            "seed": int(row["seed"]),
                            "mse": float(row["mse"]),
                            "mae": float(row["mae"]),
                            "test_windows": int(row["test_windows"]),
                            "checkpoint": row["checkpoint"],
                        })
                    except (KeyError, ValueError) as exc:
                        failures.append({
                            "job": record["name"],
                            "error": f"Invalid result row: {exc}",
                        })

        if failure_file.exists():
            try:
                for item in json.loads(failure_file.read_text(encoding="utf-8")):
                    failures.append({
                        "job": record["name"],
                        "error": item.get("error", "unknown failure"),
                    })
            except Exception as exc:
                failures.append({
                    "job": record["name"],
                    "error": f"Cannot read failures.json: {exc}",
                })

        if record["returncode"] != 0:
            failures.append({
                "job": record["name"],
                "error": (
                    f"Child exited with code {record['returncode']}; "
                    f"see {record['log']}"
                ),
            })

    fields = [
        "dataset", "mode", "seed", "mse", "mae",
        "test_windows", "checkpoint",
    ]
    with (output_dir / "results_all.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    (output_dir / "jobs.json").write_text(
        json.dumps(job_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "failures_all.json").write_text(
        json.dumps(failures, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "# Phase 1 parallel summary",
        "",
        "Protocol is defined by phase1_experiment.py.",
        "Compare runs within this experiment, not directly with README scores.",
        "",
        "Values are mean ± sample standard deviation.",
        "Paired differences use only seeds with both successful results.",
        "",
        "| Dataset | Mode | MSE | MAE |",
        "|---|---|---:|---:|",
    ]

    for dataset in datasets:
        for mode in ("baseline", "v"):
            subset = [
                r for r in rows
                if r["dataset"] == dataset and r["mode"] == mode
            ]
            lines.append(
                f"| {dataset} | {mode} | "
                f"{format_mean_std([r['mse'] for r in subset])} | "
                f"{format_mean_std([r['mae'] for r in subset])} |"
            )

    lines.extend([
        "",
        "## Paired differences: V minus baseline",
        "",
        "| Dataset | MSE difference | MAE difference |",
        "|---|---:|---:|",
    ])

    for dataset in datasets:
        baseline = {
            r["seed"]: r for r in rows
            if r["dataset"] == dataset and r["mode"] == "baseline"
        }
        v_results = {
            r["seed"]: r for r in rows
            if r["dataset"] == dataset and r["mode"] == "v"
        }
        common = sorted(set(baseline) & set(v_results))
        mse_diffs = [
            v_results[s]["mse"] - baseline[s]["mse"] for s in common
        ]
        mae_diffs = [
            v_results[s]["mae"] - baseline[s]["mae"] for s in common
        ]
        lines.append(
            f"| {dataset} | {format_mean_std(mse_diffs)} | "
            f"{format_mean_std(mae_diffs)} |"
        )

    lines.extend([
        "",
        f"Completed jobs: {len(job_records)}",
        f"Successful model evaluations: {len(rows)}",
        f"Failure records: {len(failures)}",
        "",
        "See jobs.json, failures_all.json and the individual job logs.",
    ])

    (output_dir / "summary_all.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpus", nargs="+", required=True,
        help="Physical GPU IDs or GPU UUIDs, e.g. 4 6 7",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["weather", "ETTh1", "ETTm1"],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int,
        default=[42, 123, 2025],
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "child_args", nargs=argparse.REMAINDER,
        help="Arguments after -- are passed to phase1_experiment.py",
    )
    args = parser.parse_args()

    if not CHILD.is_file():
        parser.error(f"Missing child script: {CHILD}")

    if len(set(args.gpus)) != len(args.gpus):
        parser.error("GPU IDs must not be duplicated")

    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Dataset names must not be duplicated")

    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must not be duplicated")

    child_args = list(args.child_args)
    if child_args and child_args[0] == "--":
        child_args = child_args[1:]

    # The controller owns these arguments, so each child cannot override them.
    reserved = {"--datasets", "--seeds", "--output", "--device"}
    for item in child_args:
        if item.split("=")[0] in reserved:
            parser.error(
                f"{item} is controlled by phase1_parallel.py; "
                "do not pass it after --"
            )

    # Avoid accidentally escaping a scheduler/container allocation.
    inherited_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited_visible is not None:
        allowed = {
            item.strip() for item in inherited_visible.split(",")
            if item.strip()
        }
        if not set(args.gpus).issubset(allowed):
            parser.error(
                "CUDA_VISIBLE_DEVICES is already set to "
                f"{inherited_visible!r}. Requested GPUs are not a subset. "
                "Use the identifiers allocated to this process or ask the "
                "administrator; do not override scheduler restrictions."
            )

    output_dir = Path(args.output).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    manifest = {
        "command": sys.argv,
        "gpus": args.gpus,
        "datasets": args.datasets,
        "seeds": args.seeds,
        "child_args": child_args,
        "inherited_cuda_visible_devices": inherited_visible,
        "child_script": str(CHILD),
    }
    (output_dir / "parallel_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    jobs = queue.Queue()
    for dataset in args.datasets:
        for seed in args.seeds:
            jobs.put((dataset, seed))

    records = []
    lock = threading.Lock()
    make_report(output_dir, args.datasets, records)

    def worker(gpu):
        while True:
            try:
                dataset, seed = jobs.get_nowait()
            except queue.Empty:
                return

            name = f"{dataset}_seed{seed}"
            job_dir = output_dir / "jobs" / name
            log_path = output_dir / f"{name}.log"
            job_dir.parent.mkdir(parents=True, exist_ok=True)

            command = [
                sys.executable,
                "-u",
                str(CHILD),
                "--datasets", dataset,
                "--seeds", str(seed),
                "--device", "cuda:0",
                "--output", str(job_dir),
                "--fail-fast",
                *child_args,
            ]

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env["PYTHONUNBUFFERED"] = "1"

            print(
                f"[START] GPU={gpu} job={name} log={log_path}",
                flush=True,
            )

            returncode = -1
            launch_error = None

            try:
                with log_path.open("w", encoding="utf-8") as log:
                    log.write("Command: " + repr(command) + "\n")
                    log.write(f"CUDA_VISIBLE_DEVICES={gpu}\n\n")
                    log.flush()

                    process = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                    returncode = process.wait()

            except Exception as exc:
                launch_error = repr(exc)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\nController launch error: {launch_error}\n")

            record = {
                "name": name,
                "dataset": dataset,
                "seed": seed,
                "gpu": gpu,
                "returncode": returncode,
                "launch_error": launch_error,
                "job_dir": str(job_dir),
                "log": str(log_path),
                "command": command,
            }

            with lock:
                records.append(record)
                make_report(output_dir, args.datasets, records)

            print(
                f"[END] GPU={gpu} job={name} returncode={returncode}",
                flush=True,
            )
            jobs.task_done()

    threads = [
        threading.Thread(target=worker, args=(gpu,), daemon=False)
        for gpu in args.gpus
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    print(f"\nCombined report: {output_dir / 'summary_all.md'}", flush=True)
    failed = any(record["returncode"] != 0 for record in records)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())