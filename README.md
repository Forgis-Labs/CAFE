<div align="center">

<img src="assets/cafe-banner.png" alt="CAFE: Classification, Anomaly identification, Forecasting Events" width="100%"/>

**A benchmark for frozen time-series encoders on real recordings from physical systems.**

[Leaderboard](https://huggingface.co/spaces/Forgis/CAFE-leaderboard) · [Data](https://huggingface.co/datasets/Forgis/CAFE) · [Submit a model](#submit-a-model)

</div>

CAFE measures how useful a time-series model's frozen embeddings are on wind turbines, robot arms, spacecraft,
seismometers, rivers and heat pumps. The model is used as released: CAFE calls it on the recordings, takes the
embeddings, and fits the same small head on them for every model. A difference in score is therefore a difference in the
embeddings.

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

```bash
git clone https://github.com/Forgis-Labs/CAFE && cd CAFE
pip install -e .
cafe reproduce          # rebuilds every number above from results/cells.npz and checks it, about 40 s on a laptop CPU
```

## Score your own model

Write an encoder: a class with one method that turns recordings into embeddings.

```python
import numpy as np
import cafe

class MyEncoder(cafe.Encoder):
    name = "my-model"
    max_len = 512                # longer recordings arrive as their most recent 512 samples

    def embed(self, x):          # float32 [n, channels, time] -> float32 [n, d]
        return my_model(x)       # d may depend on the number of channels, not on n
```

Then download the data (5.7 GB) and score it:

```bash
pip install -e ".[score]"    # or ".[release]" for the exact versions of the release
cafe download                # to ~/cafe-data, or set CAFE_DATA
cafe score --encoder my_encoder.py:MyEncoder
```

`cafe score` embeds all 46 datasets, fits the heads in 8 worker processes, writes `runs/my-model/cells.npz`, and prints
the leaderboard with your model added, its tier and its Elo. A run can be stopped and resumed. The heads take a few
minutes for narrow embeddings and up to about two hours for very wide ones on 8 CPU cores, plus the time your model
needs to embed. [`examples/meanstd.py`](examples/meanstd.py) is a complete encoder in 14 lines (CAFE 0.6501);
[`examples/zero.py`](examples/zero.py) is the ZERO reference row.

The encoder never sees labels. The engine owns everything else: windows, the input rule for short and long recordings,
the heads, the metrics and the bootstrap. Options are listed by `cafe score -h`; `Encoder` documents the input rule
and `store_float16`, which an encoder whose embeddings exceed the float16 range sets to `False`.

## Submit a model

```bash
mkdir submissions/my-model
cp runs/my-model/cells.npz submissions/my-model/
cp my_encoder.py submissions/my-model/encoder.py
# write submissions/my-model/model.json, format in submissions/README.md
cafe check-submission submissions/my-model
cafe leaderboard                                                   # site/index.html, with your model ranked
```

Then open a pull request. The checks rerun the reproduction and the submission check, and show the leaderboard with
your model in the job summary. The [rules and the review](submissions/README.md) are short: a frozen encoder, no labels,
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

- **Readout.** Each model has one readout (its native embedding, or the output of an intermediate block), chosen
  once on validation data and fixed for every task.
- **Cells.** Every (model, dataset) pair yields a cell: the score and 10,000 paired bootstrap draws over the test
  material. All models share the same draws, so differences between models are paired.
- **Scores and intervals.** A task score is the mean of its datasets, draw by draw; intervals are the 2.5 and 97.5
  percentiles. "Practically equal" means the interval of a difference lies within ±0.01.
- **Elo.** A Bradley-Terry fit to all dataset-level duels, anchored at ZERO = 1000. Adding a model refits the pool, so
  the other Elo values move by a few points; scores, intervals and tiers of the released models do not change.

The full protocol, the datasets and the readout study are described in the technical report.

## Reproducibility

`cafe reproduce` is exact: every score, interval, tier, verdict and Elo value in `results/board.json` follows from
`results/cells.npz`. Rescoring a model with the engine reproduces its cells to floating-point precision. Tested with
ZERO on all 12 A and 15 FE datasets and 12 of 19 C datasets, with the versions of the `release` extra; newer versions
changed one cell of the example encoder by 4e-6. On the other 7 C datasets the released ZERO cells were computed on aarch64, where the logistic-regression
solver ends at a slightly different optimum on raw-scale features; on x86 ZERO's C score moves by 0.0003.

```bash
pip install -e ".[release,test]" && pytest      # the reproduction, plus an engine check against the released cells
```

## Citation

```bibtex
@techreport{forgis2026saturn,
  title       = {Saturn: a frontier time-series foundation model for physical systems},
  author      = {Petersen, Jonas and Jawahar, Pratik and Maggioni, Riccardo},
  institution = {Forgis},
  year        = {2026}
}
```

## Licence

The code is released under the MIT licence. The datasets keep their own licences, listed in `cafe/datasets.json`.
Results for a model are subject to that model's licence; TimesFM-3, for instance, is released under a non-commercial
licence.

<p align="center">
  <a href="https://forgis.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/forgis-logo-light.svg">
      <img src="assets/forgis-logo-dark.svg" alt="Forgis" height="32">
    </picture>
  </a>
</p>
