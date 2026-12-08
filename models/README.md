# A121 breathing-phase checkpoint

`a121-tcn.pt` is the project's seed-0 TCN from the `real` comparison run. It was trained on project recordings from scratch, with online augmentation. It takes chest motion, velocity and echo strength at 20 Hz. The checkpoint contains model configuration, weights and decoding parameters.

The desktop app and Studio use this checkpoint for live inference. Install the `ml` extra to load it. The separate belt-pretrained TCN used for the research replay experiments can be selected in the desktop app's settings if you have that checkpoint. The bundled model's outputs should be attributed to the `real` run.
