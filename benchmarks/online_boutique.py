"""Prepare the Online Boutique RE3 trace windows from pinned RCAEval data."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from public_files import read_public_file


REVISION = "8b6c06a7a15bcecdbf70b611a13b789c5925dc17"
INDEX_SHA256 = "ec0008c90d0c97076bc98370ac824c3c5a49be95d00bd6d6044ea8061861d271"
SOURCE = f"https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/{REVISION}"
PILOT_GROUPS = {("adservice", "f3"), ("cartservice", "f1")}
NORMAL_MINUTES = 10
FIT_MINUTES = 5
DETECTION_MINUTES = 5
MINUTE_US = 60_000_000
RPC_SERVICE = re.compile(r"^/?(?:grpc\.)?hipstershop\.([A-Za-z][A-Za-z0-9]*)/")
UNKNOWN_SERVICE = "<unseen service>"
OUTCOMES = (
    ("missing", "other")
    + tuple(f"gRPC {code}" for code in range(17))
    + tuple(f"HTTP {hundreds}xx" for hundreds in range(1, 6))
)
Category = tuple[str, str]


@dataclass(frozen=True)
class Case:
    name: str
    service: str
    fault: str
    repetition: int
    onset: int
    trace_rows: int


def load_cases() -> tuple[list[Case], list[Case]]:
    data = read_public_file(f"{SOURCE}/cases.parquet", 2_000_000)
    if sha256(data).hexdigest() != INDEX_SHA256:
        raise ValueError("The publisher's case index differs from the pinned index")
    columns = [
        "case", "dataset", "root_cause_service", "fault",
        "repetition", "inject_time", "has_traces", "n_traces",
    ]
    cases = []
    for row in pq.read_table(pa.BufferReader(data), columns=columns).to_pylist():
        if row["dataset"] != "RE3-OB":
            continue
        if not row["has_traces"] or not re.fullmatch(r"re3ob_[a-z0-9_]+", row["case"]):
            raise ValueError(f"Unexpected case or unavailable traces: {row['case']}")
        cases.append(Case(
            row["case"], row["root_cause_service"], row["fault"],
            row["repetition"], row["inject_time"], row["n_traces"],
        ))
    cases.sort(key=lambda case: case.onset)
    if len(cases) != 30 or len({case.name for case in cases}) != len(cases):
        raise ValueError("The Online Boutique index must contain 30 distinct cases")
    development = [case for case in cases if case.repetition == 1]
    test = [
        case for case in cases if case.repetition in (2, 3)
        and (case.service, case.fault) not in PILOT_GROUPS
    ]
    if len(development) != 10 or len(test) != 16 or development[-1].onset >= test[0].onset:
        raise ValueError("Unexpected Online Boutique development or test cases")
    return development, test


def category(emitter: str, operation: str | None, status: int | None) -> Category:
    target = RPC_SERVICE.match(operation or "")
    service = target[1].lower() if target else emitter
    if not service or service == UNKNOWN_SERVICE:
        raise ValueError("A trace event requires a service name")
    if status is None:
        outcome = "missing"
    elif 0 <= status <= 16:
        outcome = f"gRPC {status}"
    elif 100 <= status <= 599:
        outcome = f"HTTP {status // 100}xx"
    else:
        outcome = "other"
    return service, outcome


def read_windows(case: Case) -> list[Counter[Category]]:
    path = f"{case.name}/traces.parquet"
    data = read_public_file(f"{SOURCE}/{path}", 16_000_000)
    span = pq.read_table(pa.BufferReader(data), columns=[
        "startTime", "startTimeMillis", "duration",
        "serviceName", "operationName", "statusCode",
    ])
    if span.num_rows != case.trace_rows:
        raise ValueError(f"{path}: row count differs from the case index")
    time_columns = ["startTime", "startTimeMillis", "duration"]
    if any(span[column].null_count for column in time_columns):
        raise ValueError(f"{path}: missing time or duration")
    start, millis, duration = (span[column].to_numpy() for column in time_columns)
    if not np.array_equal(start // 1_000, millis) or np.any(duration < 0):
        raise ValueError(f"{path}: inconsistent clock or negative duration")
    anchor = case.onset // 60
    first_minute = anchor - NORMAL_MINUTES
    last_minute = anchor + DETECTION_MINUTES
    if start.min() > first_minute * MINUTE_US or start.max() < last_minute * MINUTE_US:
        raise ValueError(f"{path}: the recording does not cover the required minutes")
    completed_minute = (start + duration) // MINUTE_US
    indices = np.flatnonzero((completed_minute >= first_minute) & (completed_minute < last_minute))
    kept = span.take(pa.array(indices))
    keys = zip(*(kept[name].to_pylist() for name in ("serviceName", "operationName", "statusCode")))
    windows: list[Counter[Category]] = [Counter() for _ in range(last_minute - first_minute)]
    for minute, values in zip(completed_minute[indices], keys, strict=True):
        windows[int(minute) - first_minute][category(*values)] += 1
    if any(not counts for counts in windows):
        raise ValueError(f"{path}: an evaluation minute contains no trace records")
    return windows


def prepare() -> dict[str, np.ndarray]:
    development_cases, test_cases = load_cases()
    cases = development_cases + test_cases
    with ThreadPoolExecutor(max_workers=2) as workers:
        development = list(workers.map(read_windows, development_cases))
        services = sorted({
            service
            for run in development
            for counts in run[:FIT_MINUTES]
            for service, _ in counts
        })
        features = [(service, outcome) for service in (*services, UNKNOWN_SERVICE) for outcome in OUTCOMES]
        windows = development + list(workers.map(read_windows, test_cases))
    columns = {key: i for i, key in enumerate(features)}
    minutes = NORMAL_MINUTES + DETECTION_MINUTES
    matrix = np.zeros((len(cases) * minutes, len(features)), dtype=np.int64)
    for row, counts in enumerate(window for run in windows for window in run):
        for key, count in counts.items():
            column = columns.get(key, columns[UNKNOWN_SERVICE, key[1]])
            matrix[row, column] += count

    indices = np.arange(len(matrix)).reshape(len(cases), minutes)
    fit_count = len(development_cases)
    onsets = np.array([case.onset for case in cases])
    minutes_relative = np.arange(-NORMAL_MINUTES, DETECTION_MINUTES)
    starts = (onsets[:, None] // 60 + minutes_relative) * 60
    return dict(
        counts=matrix,
        labels=np.tile(minutes_relative >= 0, len(cases)).astype(np.int64),
        categories=np.array(features),
        window_start=starts.ravel(),
        offset_end_s=(starts + 60 - onsets[:, None]).ravel(),
        episode=np.repeat(np.arange(len(cases)), minutes),
        case_ids=np.array([case.name for case in cases]),
        case_services=np.array([case.service for case in cases]),
        fit=indices[:fit_count, :FIT_MINUTES].ravel(),
        calibration=indices[:fit_count, FIT_MINUTES:NORMAL_MINUTES].ravel(),
        development=indices[:fit_count].ravel(),
        test=indices[fit_count:].ravel(),
    )
