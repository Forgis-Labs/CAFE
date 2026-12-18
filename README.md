<div align="center">

<img src="assets/cafe-banner.jpg" alt="CAFE: Classification, Anomaly identification, Forecasting Events, by Forgis" width="100%"/>

**A benchmark for frozen time-series encoders on real recordings from physical systems.**

[Leaderboard](https://huggingface.co/spaces/Forgis/CAFE-leaderboard) · [Data](https://huggingface.co/datasets/Forgis/CAFE) · [Technical report](https://www.forgis.com/papers/saturn.pdf) · [Submit a model](#submit-a-model)

</div>

CAFE measures how useful a time-series model's frozen embeddings are on wind turbines, robot arms, spacecraft,
seismometers, rivers and heat pumps. The model is used as released: CAFE calls it on the recordings, takes the
embeddings, and fits the same small head on them for every model. A difference in score is therefore a difference in the
representation.

| Task | Datasets | Question | Head | Metric |
|---|--:|---|---|---|
| **C**, classification | 19 | what does the recording show? | logistic regression | balanced accuracy |
| **A**, anomaly identification | 12 | is this window abnormal, given a normal prefix? | kNN distance (k = 5) | VUS-PR |
| **FE**, forecasting events | 15 | will an event occur within the lead time? | ridge, one per lead time | AUROC |

Every metric is chance-normalised, so 0.5 is chance and 1.0 is perfect. The CAFE score is the arithmetic mean of C, A
and FE.

## Leaderboard

The leaderboard is on [Hugging Face](https://huggingface.co/spaces/Forgis/CAFE-leaderboard). It is built from
[`results/`](results) (the released models' per-dataset cells and [`models.csv`](results/models.csv)) and
[`submissions/`](submissions) by `cafe leaderboard`, and republished on every change to this repository.

## Quickstart

With [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/Forgis-Labs/CAFE && cd CAFE
uv sync
uv run cafe reproduce   # rebuilds every number above from results/cells.npz and checks it, about 40 s on a laptop CPU
```

## Score your own model

Write an encoder: a class with one method that turns recordings into embeddings.

```python
import cafe

class MyEncoder(cafe.Encoder):
    name = "my-model"
    max_len = 512                # longer recordings arrive as their most recent 512 samples

    def embed(self, x):          # float32 [n, channels, time] -> float32 [n, d]
        ...                      # d may depend on the number of channels, not on n
```

[`examples/my_encoder.py`](examples/my_encoder.py) is a template that runs as is, with a small stand-in model in place
of yours: `cp examples/my_encoder.py my_encoder.py` and replace `load_model()`.

Then download the data (5.7 GB) and score it:

```bash
uv sync --extra score                      # or --extra release for the exact versions of the release
uv run cafe download --accept-restricted   # all 46 datasets, to ~/cafe-data or $CAFE_DATA; 3 restrict use, see Data
uv run cafe score --encoder my_encoder.py:MyEncoder
```

`cafe score` embeds all 46 datasets, fits the heads in 8 worker processes, writes `runs/my-model/cells.npz`, and prints
the leaderboard with your model added, its tier and its Elo. A run can be stopped and resumed. The heads take a few
minutes for narrow embeddings and up to about two hours for very wide ones on 8 CPU cores, plus the time your model
needs to embed. [`examples/meanstd.py`](examples/meanstd.py) is a complete encoder in 14 lines (CAFE 0.6501).

The encoder never sees labels. The engine owns everything else: windows, the input rule for short and long recordings,
the heads, the metrics and the bootstrap. Options are listed by `cafe score -h`; `Encoder` documents the input rule
and `store_float16`, which an encoder whose embeddings exceed the float16 range sets to `False`.

### Select a readout without touching test scores

To pick one readout from a menu of candidates (e.g. native, quarter, middle, final) strictly on non-test data:

```bash
uv run cafe validate --encoder my_encoder.py:Quarter --out val_runs
uv run cafe validate --encoder my_encoder.py:Middle  --out val_runs
uv run cafe validate --encoder my_encoder.py:Final   --out val_runs
uv run cafe select-readout val_runs/my-model-quarter val_runs/my-model-middle val_runs/my-model-final
```

`cafe validate` runs C training-split CV and FE 3-fold inner block-CV only (no test row or test label is read; public
CAFE 1.0 distributes Eval-only series for A), writing `validation.json` per candidate. `cafe select-readout` picks the
first candidate in menu order within `0.005` of the highest validation CAFE score.

## Submit a model

```bash
mkdir submissions/my-model
cp runs/my-model/cells.npz submissions/my-model/
cp my_encoder.py submissions/my-model/encoder.py
# write submissions/my-model/model.json, format in submissions/README.md
uv run cafe check-submission submissions/my-model
uv run cafe leaderboard                                            # site/index.html, with your model ranked
```

Then open a pull request. The checks rerun the reproduction and the submission check, and show the leaderboard with
your model in the job summary. The [rules and the review](submissions/README.md) are short: a frozen, single-pass hidden-state encoder, no labels,
no CAFE recording in the pretraining data, public weights. We rerun a sample of datasets before listing a model as
verified; a model that would place in the top 10 is listed only after we retrain it from its training script and
pretraining corpus.

## Data

46 datasets built from published recordings: UCR archive tasks, seismology, wind farms, district heating, robot arms,
spacecraft telemetry, rivers, ocean buoys, laboratory friction experiments and heat pumps. Each has its source,
licence and the sha256 of every file in [`cafe/datasets.json`](cafe/datasets.json); `cafe verify-data` checks a
download.

Three datasets have licences that restrict use: gas251 (research use only), UR5E (CC BY-NC 4.0) and NASA (no data
licence stated). `cafe download` skips them unless you pass `--accept-restricted`, and a model joins the leaderboard
only with all 46.

## Method in brief

- **Readout.** Each model exposes one frozen, single-pass hidden-state readout, selected once on the validation split
  (`cafe validate` + `cafe select-readout`) from the standard menu (native embedding, or pooled quarter, middle, or
  final block) and any architectural readout of the model (Section 3.2 of the
  [technical report](https://www.forgis.com/papers/saturn.pdf)), then kept fixed across all tasks.
- **Cells.** Every (model, dataset) pair yields a cell: the score and 10,000 paired bootstrap draws over the test
  material. All models share the same draws, so differences between models are paired.
- **Scores and intervals.** A task score is the mean of its datasets, draw by draw; intervals are the 2.5 and 97.5
  percentiles. "Practically equal" means the interval of a difference lies within ±0.01.
- **Elo.** A Bradley-Terry fit to all dataset-level duels, on a fixed scale. Adding a model refits the pool, so the
  other Elo values move by a few points and tiers are recomputed; the scores and intervals of the released models do
  not change.

The full protocol, the datasets and the readout study are described in the
[technical report](https://www.forgis.com/papers/saturn.pdf) ([overview](https://www.forgis.com/papers/saturn)).

## Reproducibility

`cafe reproduce` is exact: every score, interval, tier, verdict and Elo value in `results/board.json` follows from
`results/cells.npz`. `cafe score` is deterministic: with the versions of the `release` extra, rerunning an encoder
gives identical cells, on Linux and Windows. Newer library versions changed one cell of the example encoder by 4e-6.

```bash
uv sync --extra release --extra test && uv run pytest      # the reproduction, plus an engine check against stored cells
```

## Licence

The code is released under the MIT licence. The datasets keep their own licences, listed in `cafe/datasets.json`.
Results for a model are subject to that model's licence; TimesFM-3, for instance, is released under a non-commercial
licence.
