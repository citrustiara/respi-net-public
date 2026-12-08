# A121 breathing-phase checkpoint

`a121-tcn.pt` is the demonstration model for live inference in RespiNet and Studio. It takes chest motion, velocity and echo strength at 20 Hz. Install the `ml` extra to load it.

The TCN was trained from scratch with seed 0 on project radar recordings from one participant. The training, validation and test splits contain 77, 25 and 86 windows, respectively. Training used online scaling and time-shift augmentation. The checkpoint contains model configuration, weights and decoding parameters.

## Local research checkpoints

The local working copy keeps the research models at their original `runs/` paths. Git ignores that directory. The checked-in model above is the default in a fresh clone.

| Local path | Models |
| --- | --- |
| `runs/breath_phase/compare_v1/` | The original app and the TCN/GRU training comparisons |
| `runs/breath_phase/target_v1/` and `runs/breath_phase/context_v1/` | Target-domain training and context-shift variants |
| `runs/breath_phase/crossval_v1/`, `crossval_c_v1/`, `crossval_d_v1/` | Saved folds and seeds for the breathing-phase cross-validation |
| `runs/breath_phase/noart_v1/` and `runs/breath_phase/pauses_v1/` | Training without artificial data and the pause experiments |
| `runs/sleep_heart_rate/` | Shared-encoder heart-rate models with and without pretraining |

Select `runs/breath_phase/compare_v1/pretrain_tcn_s0/model.pt` in the desktop app's **Ustawienia** to run the original belt-pretrained TCN. The context-shift benchmarks and heart-rate experiments use their own scripts. Scores from the thesis should identify the run and seed that produced them.

`runs/checkpoint-index.json` records SHA-256 digests for the local files and their source checkpoints. The copies preserve weights and inference settings. They retain aggregate metrics where available and omit source paths and recording metadata. The research scripts may also require their original input datasets.

## Training record

The primary participant's original runs were selected from the fine-tuning export with the existing session splits. Offline augmented copies and all other participants' runs were excluded. The training input is kept locally.

```bash
uv run --locked --extra ml python tools/train_breath_phase_model.py primary-participant.npz \
  --model tcn --device cpu --seed 0 --augment --name primary-tcn
```

The packaged checkpoint contains the inference fields from the saved model. Its SHA-256 is `df6567d6a49d9183a36fb5f7fa63026577fabe31c10b8c36453b1b628a2a8ed6`.
