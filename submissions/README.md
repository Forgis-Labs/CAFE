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

CAFE evaluates frozen latent representations of time-series encoders. The protocol and readout study are described in
Section 3.2 of the [technical report](https://www.forgis.com/papers/saturn.pdf)
([overview](https://www.forgis.com/papers/saturn)).

1. The encoder is frozen and the same for every dataset: no fine-tuning, no per-dataset settings, no code that
   recognises a CAFE dataset.
2. `embed(x)` runs a single forward pass per recording and returns a representation derived directly from the encoder's
   frozen hidden states (its native embedding, or pooled quarter, middle, final, or multi-block states), without
   multi-pass ensembling or features computed outside the encoder's internal representations.
3. Single-layer pooling (native, quarter, middle, or final block) is the standard readout menu. A custom hidden-state
   readout may be included to expose an architectural feature of the model (such as a CLS token or multi-depth pooling).
   The final readout is selected once from these candidates on the validation split (`cafe validate` + `cafe select-readout`,
   which read training-split CV on C and 3-fold inner block-CV on FE only, never test labels) and kept fixed across all tasks.
4. It sees recordings only, never labels; `encoder.py` loads nothing but its own weights.
5. Its pretraining data contains no CAFE recording. Name every pretraining source in `model.json`.
6. Weights and code are public at the links given.

## Review

Every pull request runs the format check, the reproduction of the released numbers and the leaderboard build. A
maintainer then:

1. Reads `encoder.py` against rules 1 to 4.
2. Runs `cafe verify submissions/<model>`, which reruns the encoder on 2 datasets per task drawn at random and
   compares each score with the submitted cell (pass: within 0.002). The rerun uses the encoder from its public weights.
3. Sets `"verified": true` in `model.json` and merges. The model is listed as verified.

A submission that would place in the top 10 is listed only after a full rescoring, so it also needs the architecture,
the training script and the pretraining corpus. In addition:

4. `cafe verify submissions/<model> --all` reruns all 46 datasets.
5. Every note of `cafe check-submission` about CAFE sources in the pretraining data is resolved, and the corpus manifest
   is compared with the sources in `cafe/datasets.json` (rule 5).
6. We retrain the encoder from the training script and corpus. The retrained encoder must reach the submitted CAFE
   score within its 95% interval.
