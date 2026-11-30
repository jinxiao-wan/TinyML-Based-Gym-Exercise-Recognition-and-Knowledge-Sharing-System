# 3. Plan the model and evaluation

Pilot bench press, overhead press, bicep curls, and lateral raises. Compare the
three acceleration and three angular-velocity channels across repetitions.
Replace any movement whose wrist signal is consistently difficult to distinguish.

Use fixed-length windows and start with simple features and a small fully
connected network. Both boards should start with the same weights and four
output labels. Assign two exercise classes to each board for local training.
Exchange weights over BLE, average them, and use the shared weights in the next
round. Verify the exchange and test whether the shared model covers all four
classes.

Keep complete recording sessions on one side of the train/test split. Evaluate
both local models and the shared model using the same held-out data. Report
macro-F1, a confusion matrix, inference latency, memory, and BLE transfer time.

Train a pooled desktop baseline on the same training sessions before testing
weight averaging. This gives you a reference for how separable the four
exercises are and a way to see whether averaging helps compared with the
two local models. Fix the label order and window preprocessing across devices.
