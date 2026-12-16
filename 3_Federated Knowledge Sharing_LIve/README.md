# Federated knowledge sharing and live recognition

See the [main README](../README.md) for setup, training and evaluation.

- `ExerciseCNN_HybridLiveMenu/`: Arduino firmware and direct BLE sharing.
- `federate_cnn_hybrid_live_menu.py`: CNN training, FedAvg, prototype sharing and evaluation.
- `resume_hybrid_live.py`: resume evaluation or live recognition while the shared model remains in RAM.

Run from the repository root (PowerShell):

```powershell
$env:PYTHONPATH = (Get-Location).Path
py "3_Federated Knowledge Sharing_LIve/resume_hybrid_live.py" --port-a COM3 --port-b COM7 --data data/data
```

Replace the serial ports as needed. Do not reset the boards before resuming.
