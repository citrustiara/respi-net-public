# A121 breathing-phase checkpoints

When the local research checkpoints are available, RespiNet uses **the original thesis variant A, seed 0**. A fresh clone uses the included `models/a121-tcn.pt` to provide live phase recognition. Both take chest motion, velocity and echo strength at 20 Hz and use the `ml` extra. Select a different checkpoint in **Ustawienia**.

The bundled fresh-clone TCN was trained from scratch with seed 0 on project radar recordings from one participant. The training, validation and test splits contain 77, 25 and 86 windows, respectively. Training used online scaling and time-shift augmentation. The checkpoint contains model configuration, weights and decoding parameters.

## Thesis variants A, C and D

The local copy preserves the fold and seed checkpoints used to score A, C and D. The 116 files include intermediate training stages and the context-length comparisons required by the reported experiments. Git ignores the local `runs/` directory.

| Variant | Directory under `runs/breath_phase/` | Files |
| --- | --- | ---: |
| A | `compare_v1/`, fixed split, including the seed-0 model used in the original app | 6 |
| A | `crossval_v1/`, four held-out sessions, three seeds | 24 |
| C | `target_v1/`, two stages on the fixed split | 2 |
| C | `crossval_c_v1/`, two stages per fold and seed | 24 |
| D | `context_v1/`, three seeds for each tested context length | 12 |
| D | `crossval_d_v1/`, four context lengths per fold and seed | 48 |

The selected D model uses six seconds of future signal for offline analysis. The index at `runs/checkpoint-index.json` records SHA-256 digests for the preserved files and their original versions. The copies preserve weights and inference settings.

## Reproduce the phase results

Reproducing the thesis tables needs the original recordings and cached inputs, which are not included in this repository. With a checkout that contains them placed next to this one, run:

```bash
uv sync --python 3.12 --locked --extra ml
uv run --locked --extra ml python tools/reproduce_thesis_phases.py
```

Pass `--source /path/to/that/checkout` if it lives elsewhere. The launcher uses the original scripts and cached local data so that their recording identifiers and splits match. It evaluates the saved weights in a temporary workspace. Reports and logs go under `runs/reproduction/`, outside the checkout with the recordings.

You can rerun individual parts with `--part crossval`, `--part live`, `--part conventions`, `--part external`, `--part offline`, `--part pauses` or `--part night`. Repeat the option to select several. For a quick cross-validation check, add `--folds side80 --seeds 0`. Use the default four folds and three seeds for the thesis tables. Night features and external scoring require their original cached recordings.

The launcher covers the breathing-phase results for A, C and D. Heart-rate, sleep-stage and training-ablation experiments are not covered by the launcher.

## Training record

The primary participant's original runs were selected from the fine-tuning export with the existing session splits. Offline augmented copies and all other participants' runs were excluded. The training input is kept locally.

```bash
uv run --locked --extra ml python tools/train_breath_phase_model.py primary-participant.npz \
  --model tcn --device cpu --seed 0 --augment --name primary-tcn
```

The packaged checkpoint contains the inference fields from the saved model. Its SHA-256 is `df6567d6a49d9183a36fb5f7fa63026577fabe31c10b8c36453b1b628a2a8ed6`.
