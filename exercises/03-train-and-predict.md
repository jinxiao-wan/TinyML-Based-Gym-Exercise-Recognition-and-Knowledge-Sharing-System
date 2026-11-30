# 3. Train and classify exercises

Open [exercise_recognition.ipynb](../notebooks/exercise_recognition.ipynb)
in Jupyter, VS Code, or Colab. Put your captures and `manifest.csv` in
`recordings/` or set `DATA_DIR` in the notebook to the folder you uploaded.

Create a manifest with one row per CSV. The file paths are relative to
`DATA_DIR`. The rows below illustrate the format.

```csv
file,label,session,split
bench_press_p01_s01_20261201_090000_000001.csv,bench_press,p01_s01,train
overhead_press_p01_s02_20261201_100000_000001.csv,overhead_press,p01_s02,val
bicep_curl_p02_s01_20261201_110000_000001.csv,bicep_curl,p02_s01,test
```

Add recordings until all four classes are represented in each split. Use a
unique session ID across participants. Keep every recording from the same
session in one split so overlapping windows cannot leak across splits. To
test generalization to a new person, keep that person's sessions together.

Each CSV needs at least 119 samples with the six IMU headers, in g and degrees
per second. Keep recording rates consistent. If you reuse earlier captures
that were collected at a different rate, resample them to a common rate
before training and prediction.

Run the cells in order. To classify a new CSV, set `PREDICT_CSV` in section 5.
The notebook outputs predictions per window and a summary for the recording.
Section 6 saves the model, TensorFlow Lite export, C header, and ordered labels
in `model_output/`.

Use this desktop classifier as a baseline for the planned two-board
experiment. Start both boards with identical weights and label order. Keep
the same held-out sessions for comparisons with the local and shared models.
