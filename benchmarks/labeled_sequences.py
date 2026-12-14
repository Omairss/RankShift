"""Prepare the published ADFA-LD and OpenStack whole-record benchmarks."""
from __future__ import annotations

from collections import Counter
from hashlib import sha1
from io import BytesIO
from uuid import UUID
from zipfile import ZipFile

import numpy as np

from public_files import read_public_file


OPENSTACK = (
    "https://raw.githubusercontent.com/ait-aecid/anomaly-detection-log-datasets/"
    "5296693689e855576689ee0b98ea497bf7d8f513/openstack_parisakalaki/"
)
ADFA = (
    "https://raw.githubusercontent.com/verazuo/a-labelled-version-of-the-ADFA-LD-dataset/"
    "68bedf561f7b7abe9954a3ddc22dbf24c0d42372/ADFA-LD.zip"
)
ROLES = ("fit", "validation", "calibration", "test")
MAX_CATEGORIES = 1024
Sequence = tuple[str, bytes, int]


def download(url: str, expected_blob: str, byte_limit: int) -> bytes:
    data = read_public_file(url, byte_limit)
    git_blob = f"blob {len(data)}\0".encode() + data
    if sha1(git_blob).hexdigest() != expected_blob:
        raise ValueError(f"{url}: Git blob digest changed")
    return data


def read_adfa() -> list[Sequence]:
    data = download(ADFA, "42357559d2ef2572fa725e1501d570d3946ec31a", 3_000_000)
    labels = {"Training_Data_Master": 0, "Validation_Data_Master": 0, "Attack_Data_Master": 1}
    rows = []
    with ZipFile(BytesIO(data)) as archive:
        for member in sorted(archive.infolist(), key=lambda entry: entry.filename):
            parts = member.filename.split("/")
            if parts[0] != "ADFA-LD" or len(parts) < 3 or parts[1] not in labels:
                continue
            if not member.filename.endswith(".txt") or member.file_size > 60_000:
                continue
            rows.append((member.filename, archive.read(member), labels[parts[1]]))
    if Counter(row[2] for row in rows) != {0: 5_205, 1: 746}:
        raise ValueError("Unexpected ADFA-LD trace count")
    return rows


def read_openstack() -> list[Sequence]:
    files = (
        ("openstack_train", "d7ff1ad6faf54716068da1e1a991bf67923ca1e2", 0),
        ("openstack_test_normal", "224184c7bce6017fdb890fc31221177e013c0292", 0),
        ("openstack_test_abnormal", "8e1505bd29ac0f86e084189847892e634ed359d9", 1),
    )
    rows = []
    for filename, digest, label in files:
        for row in download(OPENSTACK + filename, digest, 1_000_000).splitlines():
            identity, sequence = row.split(b",", 1)
            key = identity.decode("ascii")
            UUID(key)
            rows.append((key, sequence, label))
    if Counter(row[2] for row in rows) != {0: 4_945, 1: 651}:
        raise ValueError("Unexpected OpenStack VM count")
    return rows


def prepare(rows: list[Sequence]) -> dict[str, np.ndarray]:
    """Split whole records by label and learn categories from normal fit rows."""
    rows = sorted(rows, key=lambda row: row[0])
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("Duplicate record identities")
    labels = np.array([row[2] for row in rows])
    rng = np.random.default_rng(0)
    parts: dict[str, list[np.ndarray]] = {role: [] for role in ROLES}
    for label in (0, 1):
        indices = rng.permutation(np.flatnonzero(labels == label))
        n = len(indices)
        edges = (0, n * 50 // 100, n * 60 // 100, n * 75 // 100, n)
        for role, start, end in zip(ROLES, edges[:-1], edges[1:], strict=True):
            parts[role].append(indices[start:end])
    indices_by_role = {role: np.sort(np.concatenate(parts[role])) for role in ROLES}
    counts_by_sequence = []
    for identity, sequence, _ in rows:
        tokens = sequence.split()
        if not tokens or any(not token.isdigit() for token in tokens):
            raise ValueError(f"Invalid event IDs in record {identity}")
        counts_by_sequence.append(Counter(map(int, tokens)))
    reference: Counter[int] = Counter()
    for index in indices_by_role["fit"]:
        if labels[index] == 0:
            reference.update(counts_by_sequence[index])
    categories = sorted(reference, key=lambda token: (-reference[token], token))[:MAX_CATEGORIES]
    columns = {token: i for i, token in enumerate(categories)}
    order = np.concatenate(list(indices_by_role.values()))
    counts = np.zeros((len(order), len(categories) + 1), dtype=np.int64)
    for i, index in enumerate(order):
        for token, count in counts_by_sequence[index].items():
            counts[i, columns.get(token, len(categories))] += count
    bounds = np.r_[0, np.cumsum([len(indices) for indices in indices_by_role.values()])]
    roles = {
        role: np.arange(start, end)
        for role, start, end in zip(ROLES, bounds[:-1], bounds[1:], strict=True)
    }
    return dict(
        counts=counts,
        labels=labels[order],
        categories=np.array([*map(str, categories), "<OTHER>"]),
        record_ids=np.array([rows[index][0] for index in order]),
        episode=np.arange(len(order)),
        **roles,
    )
