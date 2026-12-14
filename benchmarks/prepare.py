"""Download and prepare the six public RankShift benchmark populations.

Outputs are NumPy archives. Each counts row describes one window or trace;
labels mark anomalies and categories identify the count columns. Time-series
datasets also contain window_start in Unix seconds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


LOGHUB = ("bgl", "hdfs", "thunderbird")
SEQUENCES = ("adfa-ld", "openstack")
DATASETS = ("online-boutique-re3", *LOGHUB, *SEQUENCES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a public RankShift benchmark as a NumPy .npz file.",
        epilog="Requires NumPy. Install pandas for HDFS, drain3==0.9.11 for BGL, "
               "and pyarrow for Online Boutique RE3.",
    )
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--output", required=True, type=Path, help="Output path ending in .npz.")
    parser.add_argument(
        "--source", type=Path,
        help="Use an existing Loghub archive, a BGL or Thunderbird .log file, "
             "or an HDFS directory containing preprocessed/.",
    )
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.source is not None and args.dataset not in LOGHUB:
        parser.error("--source is supported for Loghub datasets")

    if args.dataset in LOGHUB:
        import loghub

        data = loghub.prepare(args.dataset, args.source)
    elif args.dataset in SEQUENCES:
        import labeled_sequences

        load = labeled_sequences.read_adfa if args.dataset == "adfa-ld" else labeled_sequences.read_openstack
        data = labeled_sequences.prepare(load())
    else:
        import online_boutique

        data = online_boutique.prepare()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **data)
    print(f"{args.dataset}: {len(data['labels']):,} observations, "
          f"{int(data['labels'].sum()):,} anomalous, {data['counts'].shape[1]:,} categories")
    print(args.output)


if __name__ == "__main__":
    main()
