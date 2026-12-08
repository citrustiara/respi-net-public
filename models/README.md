# A121 breathing-phase checkpoint

`a121-tcn.pt` is the demonstration model for live inference in RespiNet and Studio. It takes chest motion, velocity and echo strength at 20 Hz. Install the `ml` extra to load it.

The TCN was trained from scratch with seed 0 on project radar recordings from one participant. The training, validation and test splits contain 77, 25 and 86 windows, respectively. Training used online scaling and time-shift augmentation. The checkpoint contains model configuration, weights and decoding parameters.

The original research replay uses a separate belt-pretrained TCN. To run that checkpoint if you have it, select it in the desktop app's settings. Cite the checkpoint used for each reported result. Reproducing original training requires the separately obtained research inputs.

## Training record

The primary participant's original runs were selected from the fine-tuning export with the existing session splits. Offline augmented copies and all other participants' runs were excluded. The training input is kept locally.

```bash
uv run --locked --extra ml python tools/train_breath_phase_model.py primary-participant.npz \
  --model tcn --device cpu --seed 0 --augment --name primary-tcn
```

The packaged checkpoint contains the inference fields from the saved model. Its SHA-256 is `df6567d6a49d9183a36fb5f7fa63026577fabe31c10b8c36453b1b628a2a8ed6`.
