# RankShift

RankShift detects changes in categorical composition. It compares category
shares in a window with historical shares and ranks the categories whose
shares increased. For example, it can detect a rare browser gaining share
while the total request count stays flat.

## Interactive explainer

[docs/index.html](docs/index.html) runs the seven steps of the SQL query on the
paper's failed sign-in example. GitHub Pages serves it at
<https://omairss.github.io/RankShift/>.

## Run the benchmarks

Use Python 3.10. From the repository root:

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.23.5 pandas==1.5.3 drain3==0.9.11 pyarrow==14.0.2
python run_benchmarks.py
```

[The runner](run_benchmarks.py) downloads and prepares the six public
datasets on the first run, scores them with the NumPy implementation,
and prints one result row per dataset. It reuses prepared files from
`~/.cache/rankshift` on later runs. Pass `--data-dir` to use another cache.
The first Blue Gene/L and Thunderbird runs process millions of log lines.
The Thunderbird download uses about 2 GB of temporary disk space to verify
the published archive before processing it.

Run a single benchmark or prepare data from an existing archive:

```sh
python run_benchmarks.py --dataset openstack
python benchmarks/prepare.py hdfs --source HDFS_v1.zip --output data/hdfs.npz
python run_benchmarks.py --dataset hdfs --data-dir data
```

### Results and datasets

`Detected` is the number of detected anomaly targets over all targets.
`False alerts` is the number of flagged normal observations over all normal
observations. The runner picks a cutoff on each test score curve at the
stated false-alert cap and keeps tied scores together.

| Dataset | Detection unit | False-alert cap |
| --- | --- | ---: |
| [Online Boutique RE3](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/8b6c06a7a15bcecdbf70b611a13b789c5925dc17) | First anomalous minute of each fault run | 1% |
| [Thunderbird](https://doi.org/10.5281/zenodo.8196385) | First anomalous minute of each labeled run | 0.5% |
| [Blue Gene/L](https://doi.org/10.5281/zenodo.8196385) | First anomalous hour of each labeled run | 1% |
| [ADFA-LD](https://research.unsw.edu.au/projects/adfa-ids-datasets) | Complete system-call trace | 5% |
| [HDFS](https://doi.org/10.5281/zenodo.8196385) | Complete storage block | 1% |
| [OpenStack](https://github.com/ParisaKalaki/openstack-logs) | Complete VM trace | 1% |

Blue Gene/L ranks calibrated p-values from a replay that refreshes every
24 observed hours using up to 512 past hours. The other benchmarks use
fixed references. Thunderbird scores its chronological split once because
its reference and test windows are the same in all five runs of the
original comparison. HDFS
uses the first split (seed 0). The [data helpers](benchmarks/) create the
count matrices from the original sources.

## Run the tests

From the repository root, use the same Python environment:

```sh
python -m pip install pytest duckdb==1.5.4
python -m pytest -q tests
```

The tests use local fixtures to check download verification and agreement
between NumPy and DuckDB.

## Use RankShift

In [rankshift.py](rankshift.py), `reference_q` builds the reference from
category counts. Use `pearson_score` to score disjoint calibration and
inference windows, `split_conformal_pvalues` to compare inference scores
with calibration scores, and `topk_increasing_drivers` to rank categories.
Use the same category columns for all three sets, with a column for pooled
unseen values when the category set can grow. If supplied, `C` must match
the number of count columns.

[sql/rankshift.sql](sql/rankshift.sql) runs in DuckDB. It reads
`events(role, w, cat)`, with one event per row and roles `ref`, `cal`, and
`test`. Supply `category_count` for the full category map, `tau=1.0`,
`score_key_decimals=6`, `top_k`, and `alpha` as named parameters. The query
returns each test window's score, p-value, alert decision, and ranked
contributors.

## Author

RankShift is developed by Omair Shafi Ahmed ([@OmairSS](https://github.com/OmairSS)).

## License

RankShift is released under the [MIT License](LICENSE).
