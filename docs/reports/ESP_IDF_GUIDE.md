# ESP-IDF build guide

Install ESP-IDF 5.x with its toolchain and activate the environment. On Windows, use the ESP-IDF PowerShell prompt or run `export.ps1` from your ESP-IDF installation. On macOS or Linux, source `export.sh` from that installation.

In the activated shell, select the firmware directory and build:

```powershell
cd firmware/esp32_radar_adc
idf.py build
idf.py -p COM6 flash monitor
```

Replace `COM6` with the board's serial port. On Windows, `./build.ps1 -Port COM6` runs the flash and monitor steps from any directory. For the IMU firmware, run `idf.py` from `firmware/esp32_imu_stream`.

The radar firmware uses the ESP-IDF 5.x ADC oneshot API. If the compiler or `idf.py` is missing, verify that the ESP-IDF environment was activated in the current shell.
