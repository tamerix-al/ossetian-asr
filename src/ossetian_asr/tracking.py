"""Replay saved experiment metadata into local MLflow Tracking."""

import argparse
import json
import math
import shutil
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path
from time import time_ns

from .oral_review import file_hash, fingerprint, read_json, write_atomic

E0 = "e0-20261204-150918-318965/full"
E1 = "e1-20261204-162948-153932"
D1 = "d1/20261207-215645-82632b7c"


def code_version():
    package = Path(__file__).parent
    return fingerprint({path.name: file_hash(path) for path in sorted(package.glob("*.py"))})


def import_run(client, experiment, name, folder, archive_hash):
    config = read_json(folder / "run_config.json")
    metrics = read_json(folder / "metrics.json")
    history_path = folder / "history.json"
    history = read_json(history_path) if history_path.is_file() else {}
    key = fingerprint([name, config, metrics, history])
    if client.search_runs([experiment], f"tags.source_digest = '{key}' AND attributes.status = 'FINISHED'"):
        return
    run = client.create_run(experiment, run_name=name, tags={
        "source_digest": key, "source_folder": folder.name,
        "code_version": config.get("code_sha256", "unrecorded"),
        "cv_archive_sha256": config.get("archive_sha256", archive_hash),
    }).info.run_id
    try:
        for param, value in config.items():
            value = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
            if len(value) > 500:
                value = "sha256:" + fingerprint(value)
            client.log_param(run, param, value)
        for group, rows in history.items():
            for row in rows:
                step = row["step"] if "step" in row else row["epoch"]
                log_metrics(client, run, group, row, step)
        for split, values in metrics.items():
            log_metrics(client, run, split, values, 0)
    except Exception:
        client.set_terminated(run, status="FAILED")
        raise
    client.set_terminated(run)


def log_metrics(client, run, prefix, values, step):
    from mlflow.entities import Metric

    timestamp = time_ns() // 1_000_000
    items = [Metric(f"{prefix}.{name}", value, timestamp, step)
             for name, value in values.items()
             if name not in ("step", "epoch") and isinstance(value, (float, int)) and math.isfinite(value)]
    if items:
        client.log_batch(run, metrics=items)


def import_tracking(results, archive, database):
    archive_hash = file_hash(archive)
    folders = [("E0", results / E0), ("E1.1", results / E1 / "e1.1"),
               ("E1.2", results / E1 / "e1.2")]
    folders.extend((f"D1 historical {f.parent.name}", f.parent)
                   for f in sorted((results / D1).glob("*/metrics.json")))
    if (results / "e2/metrics.json").is_file():
        folders.append(("E2", results / "e2"))
    folders.extend((f"Decoding {f.parent.parent.name} {f.parent.name}", f.parent)
                   for f in sorted((results / "e2_d2").glob("*/*/metrics.json")))
    folders.extend((f.parent.name.upper(), f.parent)
                   for f in sorted(results.glob("e3.[123]/metrics.json")))
    for report in ("e3_decode", "d3_decode"):
        folders.extend((f"{report} {f.parent.name}", f.parent)
                       for f in sorted((results / report).glob("dev/*/metrics.json")))
    with tracking_client(database) as client:
        experiment = client.get_experiment_by_name("Ossetian ASR")
        exp_id = experiment.experiment_id if experiment else client.create_experiment("Ossetian ASR")
        for name, folder in folders:
            import_run(client, exp_id, name, folder, archive_hash)
    return len(folders)


@contextmanager
def tracking_client(database):
    from mlflow import MlflowClient

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as handle:
        local = Path(handle.name)
    client = None
    try:
        if database.exists():
            shutil.copyfile(database, local)
        client = MlflowClient(tracking_uri=f"sqlite:///{local.resolve().as_posix()}")
        yield client

        def snapshot(path):
            with closing(sqlite3.connect(local)) as source, closing(sqlite3.connect(path)) as target:
                source.backup(target)
        write_atomic(database, snapshot)
    finally:
        if client is not None:
            client._tracking_client.store.engine.dispose()
        local.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "archive", "database"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print("Runs available:", import_tracking(args.results, args.archive, args.database))


if __name__ == "__main__":
    main()
