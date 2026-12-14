"""Prepare the public benchmark data and report RankShift recall."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from rankshift import pearson_score, reference_q, score_key, split_conformal_pvalues


FALSE_ALERT_CAPS = {
    "online-boutique-re3": 1.0,
    "thunderbird": 0.5,
    "bgl": 1.0,
    "adfa-ld": 5.0,
    "hdfs": 1.0,
    "openstack": 1.0,
}
PREPARE_SCRIPT = Path(__file__).resolve().parent / "benchmarks" / "prepare.py"


def prepare_if_needed(dataset: str, data_dir: Path) -> Path:
    path = data_dir / f"{dataset}.npz"
    if not path.is_file():
        print(f"Preparing {dataset}...", file=sys.stderr, flush=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data_dir) as directory:
            output = Path(directory) / path.name
            subprocess.run(
                [sys.executable, str(PREPARE_SCRIPT), dataset, "--output", str(output)],
                check=True, stdout=sys.stderr,
            )
            output.replace(path)
    return path


def hdfs_split(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    fit, test = [], []
    for label in (0, 1):
        rows = np.flatnonzero(labels == label)
        rng.shuffle(rows)
        fit.append(rows[:len(rows) // 2])
        test.append(rows[3 * len(rows) // 4:])
    return np.sort(np.concatenate(fit)), np.sort(np.concatenate(test))


def bgl_replay(
    counts: np.ndarray, window_start: np.ndarray, learning_end: float, test_start: int,
) -> np.ndarray:
    learning_hour = int(learning_end) // 3600 * 3600
    replay_start = int(np.searchsorted(window_start, learning_hour, side="right"))
    if not 40 <= replay_start <= test_start < len(counts):
        raise ValueError("Blue Gene/L replay requires at least 40 past hours before testing")
    rng = np.random.default_rng(0)
    blocks = []
    for start in range(replay_start, len(counts), 24):
        history = np.arange(max(0, start - 512), start)
        fit, calibration = np.array_split(rng.permutation(history), 2)
        q = reference_q(counts[fit])
        scores = pearson_score(counts[start:start + 24], q)
        blocks.append(-split_conformal_pvalues(scores, pearson_score(counts[calibration], q)))
    return np.concatenate(blocks)[test_start - replay_start:]


def first_anomalies(labels: np.ndarray, episodes: np.ndarray | None = None) -> np.ndarray:
    anomalous = labels == 1
    continues = anomalous[:-1] & anomalous[1:]
    if episodes is not None:
        continues &= episodes[:-1] == episodes[1:]
    anomalous[1:] &= ~continues
    return anomalous


def benchmark_scores(
    dataset: str, data: np.lib.npyio.NpzFile,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts, labels = data["counts"], data["labels"]
    if (
        counts.ndim != 2 or labels.shape != (len(counts),)
        or not np.all((labels == 0) | (labels == 1))
        or np.any(counts.sum(axis=1) <= 0)
    ):
        raise ValueError(f"{dataset}: expected nonempty count rows with binary labels")

    if dataset == "bgl":
        test_start = 3 * len(labels) // 4
        keys = bgl_replay(counts, data["window_start"], data["parser_learning_end"].item(), test_start)
        test_labels = labels[test_start:]
        return keys, test_labels, first_anomalies(test_labels)

    if dataset == "thunderbird":
        fit = np.arange(len(labels) // 2)
        test = np.arange(3 * len(labels) // 4, len(labels))
    elif dataset == "hdfs":
        fit, test = hdfs_split(labels)
    else:
        fit, test = data["fit"], data["test"]

    normal_fit = fit[labels[fit] == 0]
    if not len(normal_fit):
        raise ValueError(f"{dataset}: reference requires normal fitting rows")
    keys = pearson_score(counts[test], reference_q(counts[normal_fit]))
    test_labels = labels[test]
    targets = test_labels == 1
    if dataset == "online-boutique-re3":
        keys = score_key(keys)
        targets = first_anomalies(test_labels, data["episode"][test])
    elif dataset == "thunderbird":
        targets = first_anomalies(test_labels)
    return keys, test_labels, targets


def measure_recall(
    keys: np.ndarray, labels: np.ndarray, targets: np.ndarray, cap_percent: float,
) -> tuple[int, int, int, int]:
    normal = labels == 0
    normal_keys = keys[normal]
    if not len(normal_keys) or not targets.any() or not np.all(np.isfinite(keys)):
        raise ValueError("Recall requires finite scores, normal rows, and anomaly targets")
    allowed = int(len(normal_keys) * cap_percent / 100)
    index = len(normal_keys) - allowed - 1
    cutoff = np.partition(normal_keys, index)[index]
    alerts = keys > cutoff
    return (
        int(np.count_nonzero(alerts & targets)), int(targets.sum()),
        int(np.count_nonzero(alerts & normal)), int(normal.sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", action="append", choices=FALSE_ALERT_CAPS,
        help="Run a single dataset. Repeat to select more. The default is all six.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=Path.home() / ".cache" / "rankshift",
        help="Directory for prepared datasets (default: %(default)s).",
    )
    args = parser.parse_args()

    print(f"{'Benchmark':<20} {'False-alert cap':>15} {'Detected':>12} {'Recall':>9} {'False alerts':>17}", flush=True)
    for dataset in args.dataset or FALSE_ALERT_CAPS:
        path = prepare_if_needed(dataset, args.data_dir)
        with np.load(path, allow_pickle=False) as data:
            keys, labels, targets = benchmark_scores(dataset, data)
        cap = FALSE_ALERT_CAPS[dataset]
        detected, anomalies, false_alerts, normal = measure_recall(keys, labels, targets, cap)
        print(
            f"{dataset:<20} {f'{cap:g}%':>15} {f'{detected:,}/{anomalies:,}':>12}"
            f" {f'{detected / anomalies:.1%}':>9} {f'{false_alerts:,}/{normal:,}':>17}",
            flush=True,
        )


if __name__ == "__main__":
    main()
