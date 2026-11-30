# 2. Record labeled exercise data

Run `python collect_data.py --port COM5 --samples 1000 --label lateral_raise`
with your actual serial port. The default save directory is recordings/ under
your current directory. Pass --output-dir to choose another folder.

| Command | Behavior |
| --- | --- |
| start | Start a new recording and stop automatically at the sample limit. |
| restart | Discard the current buffer after confirmation if unsaved, then start again. |
| reset | Clear the current buffer. This does not reboot the board. |
| limit 500 | Set the next run to 500 valid samples. |
| label front_raise | Set the filename prefix for the next run. |
| Ctrl+C during recording | Stop early and keep the valid samples already collected. |
| save | Write the current buffer to a new CSV. |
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
and session identifiers with each file. If USB disconnects mid-run, save
the buffered samples before quitting and reconnecting.

The recorder expects the supplied sketch's start and stop replies at 115200 baud.
If it reports a missing reply, check that you uploaded this sketch, selected
the correct port, and closed Serial Monitor. Keep the board orientation fixed
relative to the wrist. For timing-sensitive analysis, add a board-generated
sample counter and timestamp in a future capture format.
