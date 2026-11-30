# 2. Record labeled exercise data

Run `python collect_data.py --port COM5 --samples 1000 --label lateral_raise`
with your actual serial port. The default save directory is recordings/ under
your current directory. Pass --output-dir to choose another folder.

| Command | Behavior |
| --- | --- |
| Enter on a blank prompt | Start recording. The recorder saves automatically at the sample limit. |
| restart | Start a fresh take with the current settings. Earlier CSVs are kept. |
| reset | Restore the starting sample limit and label from the command line. |
| limit 500 | Set the next run to 500 valid samples. |
| label front_raise_p01_s01 | Set the next filename prefix to front raise, participant 01, session 01. |
| Ctrl+C during recording | Stop early and automatically save any valid samples already collected. |
| quit | Close the serial connection. |

Each CSV has the header `aX,aY,aZ,gX,gY,gZ`. Acceleration is in g and angular
velocity is in degrees per second. The numeric rows follow acquisition order.
The timestamp in the filename identifies the recording. The CSV does not carry
individual sample times, so use sample index for preliminary plots.

Use the same wrist and board orientation for each pilot run. Collect each
exercise in a separate file and keep a record of the participant code and
session. Compare a few repetitions before recording the full dataset. Keep
personal recordings out of Git unless the contributors agree to share them.

Choose a sample limit that covers several repetitions. The program counts
valid rows, so the exact duration depends on how quickly the board streams
samples. Use a label such as `lateral_raise_p03_s02` to keep participant
and session identifiers with each file. The label is an optional filename prefix. It does not add a CSV column.
If USB disconnects mid-run, the recorder automatically saves any valid samples
it has received. If the output folder cannot be written, the recorder tries a
temporary folder and prints the actual save path.

The recorder expects the supplied sketch's start and stop replies at 115200 baud.
If it reports a missing reply, check that you uploaded this sketch, selected
the correct port, and closed Serial Monitor. Keep the board orientation fixed
relative to the wrist. For timing-sensitive analysis, add a board-generated
sample counter and timestamp in a future capture format.
