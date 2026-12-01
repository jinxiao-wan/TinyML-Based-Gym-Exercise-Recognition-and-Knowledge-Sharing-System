# 3. Train and classify exercises

Open [exercise_recognition.ipynb](../notebooks/exercise_recognition.ipynb)
in Jupyter, VS Code, or Colab. Put your captures and `manifest.csv` in
`recordings/` or set `DATA_DIR` in the notebook to the folder you uploaded.

Record one 500-row CSV per exercise and create `manifest.csv` with the
actual filenames. Paths are relative to `DATA_DIR`.

```csv
file,label
bench_press.csv,bench_press
overhead_press.csv,overhead_press
bicep_curl.csv,bicep_curl
lateral_raise.csv,lateral_raise
```

Each recording is split in order into 250 training, 125 validation, and
125 test rows. The notebook then creates 119-row windows within each split.
This gives three training windows and one validation and test window per
exercise. Use this for a first run. For evaluation on separate sessions,
include `session` and `split` columns, assign complete sessions to `train`,
`val`, or `test`, and include all four labels in each split.

Keep sampling rates consistent across recordings.

Run the cells in order. To classify a new CSV, set `PREDICT_CSV` in section 5.
The notebook outputs predictions per window and a summary for the recording.
Section 6 saves the model, TensorFlow Lite export, C header, and ordered labels
in `model_output/`.

Use this desktop classifier as a baseline for the planned two-board
experiment. Start both boards with identical weights and label order. Keep
the same held-out sessions for comparisons with the local and shared models.
