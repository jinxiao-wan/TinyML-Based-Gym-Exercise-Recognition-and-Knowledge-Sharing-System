"""Train the exercise CNN on an Arduino and save its predictions on the PC."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from random import Random
from time import sleep

import serial

import send_window
from send_window import expect_reply, send_rows
from train_on_device import (
    CLASS_NAMES, PEOPLE, SEED, check_update_count, evaluate, load_windows, parse_values, split_windows,
)


def check_window(port, csv_file, label):
    send_window.CSV_FILE = csv_file
    rows = send_window.load_window(0)
    with serial.Serial(port, 115200, timeout=5, write_timeout=5) as board:
        sleep(2)
        board.reset_input_buffer()
        board.write(b"CNN RESET\n")
        expect_reply(board, "CNN READY")
        for update in range(1, 6):
            send_rows(board, str(label), rows)
            before = parse_values(board, "Before", 4)
            after = parse_values(board, "After", 4)
            check_update_count(board, update)
            print(f"Update {update}: {before} -> {after}")
        send_rows(board, "PREDICT", rows)
        print("Prediction:", parse_values(board, "Prediction", 4))
        check_update_count(board, 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Arduino USB port, e.g. COM5")
    parser.add_argument("--data", type=Path, default=Path("recordings"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--check", type=Path, help="Send one CSV window five times")
    parser.add_argument("--label", type=int, choices=range(4), default=2)
    parser.add_argument("--train-seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("model_output"))
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--validation-only", action="store_true")
    evaluation.add_argument("--fresh-test", type=Path, help="Folder containing fresh BP.csv, fresh SP.csv, fresh BC.csv, and fresh LR.csv")
    args = parser.parse_args()
    if args.check is not None:
        check_window(args.port, args.check, args.label)
        return
    if args.epochs < 1:
        parser.error("--epochs must be positive.")

    windows = load_windows(args.data, PEOPLE)
    train, val, test = split_windows(windows)
    if args.fresh_test:
        test = load_windows(args.fresh_test, ("fresh",))
    print(f"Windows: {len(train)} train, {len(val)} validation, {len(test)} test.")

    run = args.output / datetime.now().strftime("cnn_%Y%m%d_%H%M%S_%f")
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
        board.write(b"CNN RESET\n")
        expect_reply(board, "CNN READY")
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
                before = parse_values(board, "Before", 4)
                after = parse_values(board, "After", 4)
                updates += 1
                check_update_count(board, updates)
                training.writerow([epoch, updates, filename, start, CLASS_NAMES[label],
                                   *before, *after])

            metrics = evaluate(board, val, "validation", epoch, updates, predictions)
            history.append({"epoch": epoch, **metrics})
            train_file.flush()
            pred_file.flush()
            print(f"Epoch {epoch}: validation loss {metrics['loss']:.3f}, "
                  f"macro-F1 {metrics['macro_f1']:.3f}")

        test_metrics = None
        if not args.validation_only:
            test_metrics = evaluate(board, test, "test", args.epochs, updates, predictions)

    summary = {"model": "cnn", "classes": CLASS_NAMES, "split": "shuffled windows by class",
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
