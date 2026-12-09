"""Train and evaluate the Arduino model using labeled recordings over USB."""

import argparse
import csv
import json
from datetime import datetime
from math import isfinite, log
from pathlib import Path
from random import Random
from time import sleep

import serial

from send_window import AXES, WINDOW_SIZE, expect_reply, read_reply, send_rows

EXERCISES = ("BP", "SP", "BC", "LR")
CLASS_NAMES = ("bench_press", "overhead_press", "bicep_curl", "lateral_raise")
PEOPLE = ("jinxiao", "yingnan", "yini", "mohsin")
SEED = 42


def load_windows(folder, people):
    windows = []
    for person in people:
        for label, code in enumerate(EXERCISES):
            path = folder / f"{person} {code}.csv"
            with path.open(newline="", encoding="utf-8-sig") as file:
                reader = csv.DictReader(file)
                if not set(AXES).issubset(reader.fieldnames or []):
                    raise ValueError(f"{path.name}: expected IMU columns {', '.join(AXES)}.")
                rows = []
                for number, row in enumerate(reader, 1):
                    try:
                        values = [float(row[axis]) for axis in AXES]
                    except (ValueError, TypeError):
                        raise ValueError(f"{path.name}: invalid data row {number}.") from None
                    if not all(isfinite(value) for value in values):
                        raise ValueError(f"{path.name}: invalid data row {number}.")
                    rows.append(values)
            if len(rows) < WINDOW_SIZE:
                raise ValueError(f"{path.name}: need at least {WINDOW_SIZE} data rows.")
            for start in range(0, len(rows) - WINDOW_SIZE + 1, WINDOW_SIZE):
                windows.append((path.name, start + 1, label, rows[start:start + WINDOW_SIZE]))
    return windows


def parse_values(board, name, count):
    line = read_reply(board)
    prefix = name + " "
    if not line.startswith(prefix):
        raise RuntimeError(f"Expected {name}, got {line!r}. Re-upload the latest sketch.")
    values = [float(value) for value in line[len(prefix):].split(",")]
    if len(values) != count or not all(isfinite(value) for value in values):
        raise RuntimeError(f"Invalid {name} reply: {line!r}.")
    return values


def check_update_count(board, expected):
    expect_reply(board, f"Update {expected}")


def evaluate(board, windows, phase, epoch, updates, writer):
    matrix = [[0] * 4 for _ in range(4)]
    loss = 0.0
    for filename, start, label, rows in windows:
        send_rows(board, "PREDICT", rows)
        probabilities = parse_values(board, "Prediction", 4)
        check_update_count(board, updates)
        predicted = max(range(4), key=probabilities.__getitem__)
        matrix[label][predicted] += 1
        loss -= log(max(probabilities[label], 1e-12))
        writer.writerow([phase, epoch, filename, start, CLASS_NAMES[label],
                         CLASS_NAMES[predicted], *probabilities])

    accuracy = sum(matrix[k][k] for k in range(4)) / len(windows)
    macro_f1 = sum(
        2 * matrix[k][k] / (sum(matrix[k]) + sum(row[k] for row in matrix))
        for k in range(4)
    ) / 4
    return {"loss": loss / len(windows), "accuracy": accuracy,
            "macro_f1": macro_f1, "confusion_matrix": matrix}


def split_windows(windows):
    rng = Random(SEED)
    train, val, test = [], [], []
    for label in range(len(CLASS_NAMES)):
        group = [window for window in windows if window[2] == label]
        if len(group) < 4:
            raise ValueError(f"Need at least four windows for {CLASS_NAMES[label]}.")
        rng.shuffle(group)
        train_end = len(group) // 2
        val_end = 3 * len(group) // 4
        train.extend(group[:train_end])
        val.extend(group[train_end:val_end])
        test.extend(group[val_end:])
    for split in (train, val, test):
        rng.shuffle(split)
    return train, val, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Arduino USB port, e.g. COM5")
    parser.add_argument("--data", type=Path, default=Path("recordings"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("model_output"))
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--validation-only", action="store_true")
    evaluation.add_argument("--fresh-test", type=Path, help="Folder containing fresh BP.csv, fresh SP.csv, fresh BC.csv, and fresh LR.csv")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    windows = load_windows(args.data, PEOPLE)
    train, val, test = split_windows(windows)
    if args.fresh_test:
        test = load_windows(args.fresh_test, ("fresh",))
    print(f"Windows: {len(train)} train, {len(val)} validation, {len(test)} test.")

    run = args.output / datetime.now().strftime("arduino_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    rng = Random(args.train_seed)
    updates = 0
    history = []
    with (
        serial.Serial(args.port, 115200, timeout=5, write_timeout=5) as board,
        (run / "training.csv").open("w", newline="", encoding="utf-8") as train_file,
        (run / "predictions.csv").open("w", newline="", encoding="utf-8") as pred_file,
    ):
        sleep(2)
        board.reset_input_buffer()
        board.write(b"RESET\n")
        expect_reply(board, "RESET OK")
        training = csv.writer(train_file)
        predictions = csv.writer(pred_file)
        training.writerow(["epoch", "update", "file", "start_row", "label",
                           *[f"before_{name}" for name in CLASS_NAMES],
                           *[f"after_{name}" for name in CLASS_NAMES]])
        predictions.writerow(["split", "epoch", "file", "start_row", "label",
                              "prediction", *CLASS_NAMES])

        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            for filename, start, label, rows in train:
                send_rows(board, str(label), rows)
                parse_values(board, "Features", 12)
                before = parse_values(board, "Before", 4)
                after = parse_values(board, "After", 4)
                updates += 1
                check_update_count(board, updates)
                biases = parse_values(board, "Biases", 4)
                weights = [parse_values(board, f"Weights {k}", 12) for k in range(4)]
                training.writerow([epoch, updates, filename, start, CLASS_NAMES[label],
                                   *before, *after])

            metrics = evaluate(board, val, "validation", epoch, updates, predictions)
            history.append({"epoch": epoch, **metrics})
            snapshot = {"epoch": epoch, "updates": updates, "classes": CLASS_NAMES,
                        "weights": weights, "biases": biases}
            (run / f"model_epoch_{epoch}.json").write_text(json.dumps(snapshot, indent=2))
            train_file.flush()
            pred_file.flush()
            print(f"Epoch {epoch}: validation loss {metrics['loss']:.3f}, "
                  f"macro-F1 {metrics['macro_f1']:.3f}")

        test_metrics = None
        if not args.validation_only:
            test_metrics = evaluate(board, test, "test", args.epochs, updates, predictions)

    summary = {"model": "softmax", "classes": CLASS_NAMES, "split": "shuffled windows by class",
               "split_seed": SEED, "train_seed": args.train_seed,
               "test_source": "fresh" if args.fresh_test else "window_split", "window_counts": {"train": len(train),
               "validation": len(val), "test": len(test)},
               "validation": history, "test": test_metrics}
    (run / "metrics.json").write_text(json.dumps(summary, indent=2))
    if test_metrics is not None:
        print(f"Test accuracy {test_metrics['accuracy']:.3f}, macro-F1 {test_metrics['macro_f1']:.3f}")
        print("Confusion matrix (rows: true class, columns: predicted class)")
        print(", ".join(CLASS_NAMES))
        for row in test_metrics["confusion_matrix"]:
            print(row)
    print(f"Results saved in {run}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from None
