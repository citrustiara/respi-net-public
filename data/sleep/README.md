# A121 overnight dataset

`epochs.csv` contains 11,082 consecutive 30-second epochs within 12 separate overnight recordings from one participant. Nine nights have Garmin watch stage estimates covering 6,988 epochs. A capture where the chest was outside the measured radar range was excluded before the 12-night export. The night IDs are pseudonyms assigned independently of date order. The public table uses elapsed time from the recording start and has no calendar date or clock time.

| Column or family | Contents |
| --- | --- |
| `night`, `elapsed_s`, `hours_since_start` | Recording ID and the end time of each epoch relative to the recording start |
| `hr_bpm`, `rr_bpm`, `breath_*` | Radar-derived heart rate, respiration rate and breathing features |
| `motion_energy`, `movement_fraction`, `no_presence_fraction`, `minutes_since_movement` | Radar motion and presence features |
| `radar_rmssd_ms`, `radar_sdnn_ms` | Radar estimates of beat-to-beat variability in milliseconds |
| `heuristic_stage` | Rule-based radar stage |
| `garmin_stage`, `garmin_hr_bpm`, `garmin_rr_bpm` | Watch-derived stage, heart rate and breathing rate, aligned to the radar epochs |
| `*_med10`, `*_sd10`, `z_*` | Centred context over approximately ten minutes and robust within-night standardisation |

Empty cells indicate missing values. Watch stages are `awake`, `light`, `deep` and `rem`. They are device estimates, so comparisons measure agreement with the watch. Centred features and within-night scaling use information beyond the current epoch and are suitable for retrospective evaluation.

The table contains the inputs for the radar baseline in `tools/sleep_stage_crossval.py`. Use `--epochs data/sleep/epochs.csv`. The `--watch` ablation additionally requires private watch stress and HRV inputs. Keep whole nights together in splits. Results on these nights cover one participant and leave-one-night-out evaluation.

The original pipeline in `tools/build_sleep_epochs.py` extracts epochs from A121 recordings and aligns optional watch exports. The dataset release selects the documented columns, replaces recording names and removes wall-clock fields, raw exports, and device metadata.
