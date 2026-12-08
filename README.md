# RespiNet

RespiNet captures and analyses breathing with an Acconeer A121 radar. It includes a desktop application for live and overnight monitoring, a sensor studio for inspecting recordings, a breathing coach, and an iOS helper that streams IMU readings over BLE.

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run these commands from the repository root:

```bash
uv sync --python 3.12 --locked --extra ml
uv run --locked --extra ml respi studio --sensor a121 --open data/demo/paced-holds.csv
uv run --locked --extra ml respi app
uv run --locked --extra ml respi coach paced_12_hold
uv run --locked --extra ml pytest -q
```

The Studio demo works without hardware. It opens a recorded radar trace and plots chest motion, velocity and the range profile. The **Recordings** tab also lists the two included demos. For live monitoring, connect a USB A121 board. The app can detect its serial port and lets you adjust the measurement range in **Ustawienia**. The **Noc** tab records sessions and displays breathing and heart-rate trends.

PyTorch comes from the `ml` extra. The app loads the original thesis model A when its local checkpoint is available. A fresh clone uses the included A121 checkpoint. Choose a different model in **Ustawienia**. The [checkpoint and reproduction guide](models/README.md) covers variants A, C and D. The [app and CLI guide](docs/APP_AND_CLI.md) covers serial ports, recording, and the legacy HB100 and IMU hardware. See the [iOS setup](ios/RespiPhoneIMU/README.md) for the phone companion.

## Datasets

| Dataset | Contents |
| --- | --- |
| [Studio demos](data/demo/README.md) | Two A121 recordings with time relative to the first frame |
| [Sleep epochs](data/sleep/README.md) | 12 nights, 11,082 30-second epochs, with radar features and optional watch reference readings |
| [Provisional breathing-phase labels](docs/datasets/radar_close_v1/README.md) | Short chest traces with AI-assisted visual labels and augmented examples |

Run the leave-one-night-out baseline on the released sleep table:

```bash
uv run --locked --extra ml python tools/sleep_stage_crossval.py --epochs data/sleep/epochs.csv
```

The sleep data come from one participant. Watch labels are estimates from a consumer wearable. The evaluation describes agreement with those labels. The app and datasets are research prototypes.

## Code layout

- `src/respi_net/` contains the desktop UI, CLI, signal processing and model code.
- `tools/` contains acquisition, annotation, training and evaluation scripts. Experiments using raw or external inputs need those inputs supplied separately.
- `ios/`, `firmware/` and `hardware/` contain the phone app, ESP32 firmware and schematics.

## License

The MIT license covers the software. Distribution terms for the datasets and model weights are pending the owner's decision. For a thesis reference, cite the repository URL and the exact commit used, and distinguish the included demonstration checkpoint from any checkpoint used to produce reported results. Third-party dataset loaders are included for reproducibility. Obtain those datasets from their providers under their respective terms.
