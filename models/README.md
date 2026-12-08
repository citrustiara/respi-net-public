# A121 breathing-phase checkpoint

`a121-tcn.pt` is the demonstration model for live inference in RespiNet and Studio. It takes chest motion, velocity and echo strength at 20 Hz. Install the `ml` extra to load it.

The TCN was trained from scratch with seed 0 on project radar recordings from one participant. The training, validation and test splits contain 77, 25 and 86 windows, respectively. Training used online scaling and time-shift augmentation. The checkpoint contains model configuration, weights and decoding parameters.

The original research replay uses a separate belt-pretrained TCN. To run that checkpoint if you have it, select it in the desktop app's settings. Cite the checkpoint used for each reported result. Reproducing original training requires the separately obtained research inputs.
