"""Prepare Loghub Blue Gene/L, Thunderbird, and HDFS_v1 data.

Dataset source: https://github.com/logpai/loghub (Zhu et al., ISSRE 2023).
Use the datasets under the terms at https://doi.org/10.5281/zenodo.8196385.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from hashlib import md5
from io import TextIOWrapper
from itertools import islice
from pathlib import Path
import re
from tarfile import open as open_tar
from tempfile import TemporaryFile
from typing import BinaryIO, TextIO
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


SOURCE = "https://zenodo.org/api/records/8196385/files"
LOGHUB_ARCHIVES = {
    "bgl": ("BGL.zip", 57_489_019, "4452953c470f2d95fcb32d5f6e733f7a"),
    "hdfs": ("HDFS_v1.zip", 186_645_559, "76a24b4d9a6164d543fb275f89773260"),
    "thunderbird": ("Thunderbird.tar.gz", 2_016_100_298, "0891b048df2919dc78c99c4428686b44"),
}
HDFS_MATRIX = "preprocessed/Event_occurrence_matrix.csv"
HOUR_SECONDS = 3600
MINUTE_SECONDS = 60
THUNDERBIRD_LINES = 10_000_000
THUNDERBIRD_CATEGORIES = 1024

_DIGITS = re.compile(r"^\d+$")
_HEX = re.compile(r"^(0x)?[0-9a-fA-F]{6,}$")
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}")
_PID = re.compile(r"\[\d+\]:?$")


@contextmanager
def loghub_archive(dataset: str, source: Path | None) -> Iterator[BinaryIO]:
    if source is not None:
        with source.open("rb") as archive:
            yield archive
        return

    filename, size, checksum = LOGHUB_ARCHIVES[dataset]
    url = f"{SOURCE}/{filename}/content"
    digest = md5(usedforsecurity=False)
    with TemporaryFile() as local:
        with urlopen(url, timeout=60) as response:
            downloaded = 0
            for block in iter(lambda: response.read(1 << 20), b""):
                downloaded += len(block)
                if downloaded > size:
                    raise ValueError(f"{filename}: download exceeded the published size")
                digest.update(block)
                local.write(block)
        if downloaded != size or digest.hexdigest() != checksum:
            raise ValueError(f"{filename}: download differs from the published archive")
        local.seek(0)
        yield local


@contextmanager
def thunderbird_log(source: Path | None) -> Iterator[BinaryIO]:
    with ExitStack() as files:
        if source is not None and source.suffix not in (".gz", ".tgz"):
            yield files.enter_context(source.open("rb"))
            return
        compressed = files.enter_context(loghub_archive("thunderbird", source))
        archive = files.enter_context(open_tar(fileobj=compressed, mode="r|gz"))
        for member in archive:
            if member.name.removeprefix("./") == "Thunderbird.log" and member.isfile():
                stream = archive.extractfile(member)
                if stream is not None:
                    yield files.enter_context(stream)
                    return
        raise ValueError("Thunderbird.log is missing from the archive")


def bgl_records(open_log: Callable[[], TextIO]) -> Iterator[tuple[int, bool, str]]:
    with open_log() as stream:
        for line in stream:
            parts = line.split(" ", 9)
            if len(parts) < 10:
                continue
            try:
                epoch = int(parts[1])
            except ValueError:
                continue
            yield epoch, parts[0] != "-", parts[9].strip()


def prepare_bgl(open_log: Callable[[], TextIO]) -> dict[str, np.ndarray]:
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    first = last = None
    for epoch, _, _ in bgl_records(open_log):
        first = epoch if first is None else min(first, epoch)
        last = epoch if last is None else max(last, epoch)
    if first is None or last is None:
        raise ValueError("BGL.log contains no valid log lines")
    learning_end = first + 0.5 * (last - first)

    config = TemplateMinerConfig()
    config.profiling_enabled = False
    config.drain_sim_th = 0.4
    config.drain_depth = 4
    config.drain_max_children = 100
    config.drain_max_clusters = 5000
    config.snapshot_interval_minutes = 0
    config.snapshot_compress_state = False
    miner = TemplateMiner(config=config)
    labels: dict[int, bool] = {}
    for epoch, anomaly, message in bgl_records(open_log):
        window = epoch // HOUR_SECONDS
        labels[window] = labels.get(window, False) or anomaly
        if epoch < learning_end:
            miner.add_log_message(message)

    clusters = sorted(miner.drain.clusters, key=lambda cluster: cluster.cluster_id)
    columns = {cluster.cluster_id: i for i, cluster in enumerate(clusters)}
    windows = sorted(labels)
    rows = {window: i for i, window in enumerate(windows)}
    counts = np.zeros((len(windows), len(clusters) + 1), dtype=np.int64)
    for epoch, _, message in bgl_records(open_log):
        cluster = miner.match(message)
        column = len(clusters) if cluster is None else columns[cluster.cluster_id]
        counts[rows[epoch // HOUR_SECONDS], column] += 1
    return dict(
        counts=counts,
        labels=np.array([labels[window] for window in windows], dtype=np.int64),
        categories=np.array([*(cluster.get_template() for cluster in clusters), "<OTHER>"]),
        window_start=np.array(windows) * HOUR_SECONDS,
        parser_learning_end=np.array(learning_end),
    )


def mask_token(token: str) -> str:
    if _DIGITS.match(token):
        return "<N>"
    if _IP.match(token):
        return "<IP>"
    if _HEX.match(token):
        return "<H>"
    if "/" in token or "=" in token:
        return "<P>"
    if any(character.isdigit() for character in token):
        return "<X>"
    return token.lower()


def thunderbird_template(remainder: str) -> str:
    parts = remainder.split(None, 1)
    component = _PID.sub("", parts[0]).rstrip(":") if parts else "OTHER"
    message = parts[1] if len(parts) > 1 else ""
    masked = " ".join(mask_token(token) for token in message.split()[:6])
    return f"{component} {masked}".strip()


def prepare_thunderbird(
    stream: Iterable[bytes], line_limit: int = THUNDERBIRD_LINES,
) -> dict[str, np.ndarray]:
    by_window: dict[int, Counter[str]] = defaultdict(Counter)
    labels: dict[int, bool] = {}
    first = None
    lines = 0
    for lines, line in enumerate(islice(stream, line_limit), 1):
        fields = line.decode("utf-8", errors="ignore").split(None, 8)
        if len(fields) < 9:
            continue
        try:
            epoch = int(fields[1])
        except ValueError:
            continue
        if first is None:
            first = epoch
        window = (epoch - first) // MINUTE_SECONDS
        by_window[window][thunderbird_template(fields[8])] += 1
        labels[window] = labels.get(window, False) or fields[0] != "-"
    if lines != line_limit or first is None:
        raise ValueError(f"Expected {line_limit:,} Thunderbird lines with valid timestamps")

    windows = sorted(labels)
    reference: Counter[str] = Counter()
    for window in windows[:len(windows) // 2]:
        if not labels[window]:
            reference.update(by_window[window])
    categories = sorted(reference, key=lambda template: (-reference[template], template))[:THUNDERBIRD_CATEGORIES]
    columns = {template: i for i, template in enumerate(categories)}
    counts = np.zeros((len(windows), len(categories) + 1), dtype=np.int32)
    for row, window in enumerate(windows):
        for template, count in by_window[window].items():
            counts[row, columns.get(template, len(categories))] += count
    return dict(
        counts=counts,
        labels=np.array([labels[window] for window in windows], dtype=np.int64),
        categories=np.array([*categories, "<OTHER>"]),
        window_start=first + np.array(windows) * MINUTE_SECONDS,
    )


def prepare_hdfs(stream: BinaryIO) -> dict[str, np.ndarray]:
    import pandas as pd

    matrix = pd.read_csv(stream)
    categories = [column for column in matrix.columns if column.startswith("E")]
    counts = matrix[categories].to_numpy(dtype=np.int64)
    labels = (matrix["Label"] == "Fail").to_numpy(dtype=np.int64)
    populated = counts.sum(axis=1) > 0
    return dict(
        counts=counts[populated],
        labels=labels[populated],
        categories=np.array(categories),
        record_ids=matrix["BlockId"].to_numpy(dtype=str)[populated],
    )


def prepare(dataset: str, source: Path | None) -> dict[str, np.ndarray]:
    if dataset == "thunderbird":
        with thunderbird_log(source) as stream:
            return prepare_thunderbird(stream)
    if dataset not in LOGHUB_ARCHIVES:
        raise ValueError(f"Unknown Loghub dataset: {dataset}")
    if dataset == "bgl" and source is not None and source.suffix == ".log":
        return prepare_bgl(lambda: source.open(encoding="utf-8", errors="replace"))
    if dataset == "hdfs" and source is not None and source.is_dir():
        with (source / HDFS_MATRIX).open("rb") as stream:
            return prepare_hdfs(stream)
    with loghub_archive(dataset, source) as data, ZipFile(data) as archive:
        if dataset == "hdfs":
            with archive.open(HDFS_MATRIX) as stream:
                return prepare_hdfs(stream)
        return prepare_bgl(lambda: TextIOWrapper(archive.open("BGL.log"), "utf-8", errors="replace"))
