# Submissions

One folder per model, named like the model (`Encoder.name`):

```
submissions/my-model/
  model.json     metadata, below
  cells.npz      from runs/my-model/cells.npz (cafe score)
  encoder.py     the encoder that produced the cells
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
`site/index.html` with your model ranked, then open a pull request. The checks run again on the pull request. Scores
are listed as self-reported once merged and as verified after we rerun the encoder; a submission that would place in
the top 10 is listed only after a full rescoring, including retraining, so it also needs the architecture, the
training script and the pretraining corpus.
