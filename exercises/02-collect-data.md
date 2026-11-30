# 2. Record labeled exercise data

Run `py collect_data.py --device GymIMU-A --samples 1000 --label lateral_raise_p01_s01`.
Use `--output-dir` to save somewhere other than `recordings/`.

| Command | Behavior |
| --- | --- |
| Enter on a blank prompt | Connect over BLE, count down three seconds, and record. The collector saves automatically at the sample limit. |
| restart | Start a fresh take with the current settings. Earlier CSVs are kept. |
| reset | Restore the starting sample limit and label. |
| limit 500 | Set the next take to 500 valid samples. |
| label bicep_curl_p01_s01 | Set the filename prefix for future takes. Here p01 is participant 01 and s01 is session 01. |
| Ctrl+C during recording | Stop early and save any samples already received. |
| quit | Exit the collector. |

Use the same wrist and board orientation across recordings. Record one exercise
per CSV and use one of these class names in the training manifest.

| Exercise | Class name |
| --- | --- |
| Bench press | `bench_press` |
| Overhead press | `overhead_press` |
| Bicep curls | `bicep_curl` |
| Lateral raises | `lateral_raise` |

The CSV columns are `aX,aY,aZ,gX,gY,gZ`. The first three are in g and the last
three are in degrees per second. The sketch targets 50 Hz, so 1,000 samples
takes about 20 seconds if the board and link keep up. Each BLE packet includes
a sample counter used to report gaps. If a take has reported gaps or stops
early due to a connection error, retake it before adding it to the training
manifest. Samples received before an interruption are still saved.

The optional label only changes the filename. The training notebook reads the
class and session assignments from the manifest.
