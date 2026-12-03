# Submissions

One folder per model, named like the model (`Encoder.name`):

```
submissions/my-model/
  model.json     metadata, below
  cells.npz      from runs/my-model/cells.npz (cafe score)
  encoder.py     the encoder that produced the cells, with exactly one cafe.Encoder class
```

`model.json`:

```json
{
  "name": "my-model",
  "developer": "Example Lab",
  "parameters": "12.3M",
  "licence": "Apache-2.0",
  "weights": "https://huggingface.co/example/my-model",
  "code": "https://github.com/example/my-model",
  "pretraining_data": "what the encoder was pretrained on, with links",
  "contact": "you@example.org",
  "readout": "mean of the last block (optional)"
}
```

Check the folder with `cafe check-submission submissions/my-model` and `cafe leaderboard`, which writes
`site/index.html` with your model ranked, then open a pull request.

## Rules

1. The encoder is frozen and the same for every dataset: no fine-tuning, no per-dataset settings, no code that
   recognises a CAFE dataset.
2. It sees recordings only, never labels; `encoder.py` loads nothing but its own weights.
3. Its pretraining data contains no CAFE recording. Name every pretraining source in `model.json`.
4. Weights and code are public at the links given.

## Review

Every pull request runs the format check, the reproduction of the released numbers and the leaderboard build. A
maintainer then:

1. Reads `encoder.py` against rules 1 and 2.
2. Runs `cafe verify submissions/<model>`, which reruns the encoder on 2 datasets per task drawn at random and
   compares each score with the submitted cell (pass: within 0.002). The rerun uses the encoder from its public weights.
3. Sets `"verified": true` in `model.json` and merges. The model is listed as verified.

A submission that would place in the top 10 is listed only after a full rescoring, so it also needs the architecture,
the training script and the pretraining corpus. In addition:

4. `cafe verify submissions/<model> --all` reruns all 46 datasets.
5. Every note of `cafe check-submission` about CAFE sources in the pretraining data is resolved, and the corpus manifest
   is compared with the sources in `cafe/datasets.json` (rule 3).
6. We retrain the encoder from the training script and corpus. The retrained encoder must reach the submitted CAFE
   score within its 95% interval.
