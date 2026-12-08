# A121 breathing-phase checkpoint

`a121-tcn.pt` is the demonstration model for live inference in RespiNet and Studio. It takes chest motion, velocity and echo strength at 20 Hz. Install the `ml` extra to load it.

The TCN was trained from scratch with seed 0 on project radar recordings from one participant. The training, validation and test splits contain 77, 25 and 86 windows, respectively. Training used online scaling and time-shift augmentation. The checkpoint contains model configuration, weights and decoding parameters.

## Local checkpoints for the thesis

The local working copy keeps 18 research checkpoints under `runs/`. The checkpoints are grouped by their role in the thesis. Git ignores `runs/`; a fresh clone contains the demonstration model above.

| Model in the thesis | Local checkpoint | Files |
| --- | --- | ---: |
| A, original live TCN | `breath_phase/compare_v1/pretrain_tcn_s*/model.pt` | 3 |
| B, artificial holds | `breath_phase/pauses_v1/main/pretrain_tcn_s0/model.pt` | 1 |
| C, training on other radar datasets | `breath_phase/target_v1/stage2_a121/model.pt` | 1 |
| D, six seconds of offline context | `breath_phase/context_v1/shift_6s_s*/model.pt` | 3 |
| GRU comparison | `breath_phase/compare_v1/pretrain_gru_s0/model.pt` | 1 |
| Three comparisons of training data | `compare_v1/real_tcn_s0`, `compare_v1/copies_tcn_s0`, and `noart_v1/fixed/noart_tcn_s0` under `breath_phase/` | 3 |
| Heart rate, with and without ECG pretraining | `sleep_heart_rate/final_shared*_s*.pt` | 6 |

Paths in the table are relative to `runs/`. Select `runs/breath_phase/compare_v1/pretrain_tcn_s0/model.pt` in the desktop app's **Ustawienia** to run the original variant A. The A and D analysis scripts and the heart-rate benchmarks use all three saved seeds. The B, C, GRU and training-data entries are representative checkpoints. Reproducing the full cross-validation requires the original fold checkpoints and research inputs from the development workspace.

The sleep-stage BiGRU is implemented in [`tools/sleep_stage_sequence.py`](../tools/sleep_stage_sequence.py). Its experiments saved scores, and the training script can fit its network again.

`runs/checkpoint-index.json` records SHA-256 digests for each local file and its source checkpoint. The copies preserve weights and inference settings and include aggregate training metrics where available.

## Training record

The primary participant's original runs were selected from the fine-tuning export with the existing session splits. Offline augmented copies and all other participants' runs were excluded. The training input is kept locally.

```bash
uv run --locked --extra ml python tools/train_breath_phase_model.py primary-participant.npz \
  --model tcn --device cpu --seed 0 --augment --name primary-tcn
```

The packaged checkpoint contains the inference fields from the saved model. Its SHA-256 is `df6567d6a49d9183a36fb5f7fa63026577fabe31c10b8c36453b1b628a2a8ed6`.
