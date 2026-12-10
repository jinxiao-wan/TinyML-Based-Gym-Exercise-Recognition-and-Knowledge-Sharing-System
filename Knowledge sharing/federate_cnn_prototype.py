"""Train two Arduino CNNs locally and share their parameters over BLE."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from random import Random
from time import sleep

import serial

from send_window import expect_reply, send_rows
from train_on_device import (
    CLASS_NAMES, PEOPLE, SEED, check_update_count, evaluate, load_windows,
    parse_values, split_windows,
)

def train(board, windows, epochs):
    rng = Random(SEED)
    updates = 0
    for epoch in range(1, epochs + 1):
        rng.shuffle(windows)
        for _, _, label, rows in windows:
            send_rows(board, str(label), rows)
            parse_values(board, "Before", 4)
            parse_values(board, "After", 4)
            updates += 1
            check_update_count(board, updates)
        print(f"  Local epoch {epoch}: {updates} updates", flush=True)
    return updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port-a", required=True)
    parser.add_argument("--port-b", required=True)
    parser.add_argument("--data", type=Path, default=Path("recordings"))
    parser.add_argument("--fresh-test", type=Path, help="Use a separate fresh test session")
    parser.add_argument("--local-epochs", type=int, default=1)
    args = parser.parse_args()
    if args.port_a.casefold() == args.port_b.casefold() or args.local_epochs < 1:
        parser.error("Use two different USB ports and at least one local epoch.")
    all_train, _, test = split_windows(load_windows(args.data, PEOPLE))
    test_source = "window_split"
    if args.fresh_test is not None:
        test = load_windows(args.fresh_test, ("fresh",))
        test_source = "fresh"
    partitions = [[window for window in all_train if window[2] in labels]
                  for labels in ((0, 2), (1, 3))]
    counts = [len(windows) for windows in partitions]
    print(f"Training windows: A {counts[0]}, B {counts[1]}. Test: {len(test)} windows ({test_source}).", flush=True)

    run = Path("model_output") / datetime.now().strftime("prototype_cnn_p2p_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    print(f"Output: {run}", flush=True)
    metrics = {}
    with (
        serial.Serial(args.port_a, 115200, timeout=5, write_timeout=5) as board_a,
        serial.Serial(args.port_b, 115200, timeout=5, write_timeout=5) as board_b,
        (run / "predictions.csv").open("w", newline="", encoding="utf-8") as file,
    ):
        sleep(2)
        boards = (board_a, board_b)
        for board in boards:
            board.reset_input_buffer()
            board.write(b"CNN RESET\n")
            expect_reply(board, "PROTO READY")

        writer = csv.writer(file)
        writer.writerow(["stage", "epoch", "file", "start_row", "label",
                         "prediction", *CLASS_NAMES])
        updates = []
        for role, board, windows in zip("AB", boards, partitions):
            print(f"Training board {role}...", flush=True)
            updates.append(train(board, windows, args.local_epochs))
            stage = f"{role}_local"
            metrics[stage] = evaluate(board, test, stage, args.local_epochs, updates[-1], writer)
        file.flush()
        board_b.write(b"BLE B\n")
        expect_reply(board_b, "BLE READY")
        print("Board A -> Board B: direct BLE prototype exchange (no PC Bluetooth)", flush=True)
        old_timeout = board_a.timeout
        try:
            board_a.timeout = 900
            board_a.write(b"P2P SHARE\n")
            expect_reply(board_a, "P2P OK")
        finally:
            board_a.timeout = old_timeout
        (run / "p2p_transfer.json").write_text(json.dumps({
            "transport": "Arduino-to-Arduino BLE",
            "aggregator": "Board A",
            "method": "disjoint-label prototype union",
            "encoder": "shared frozen deterministic CNN initialization",
            "prototype_table_bytes": 528,
            "unique_peer_class_bytes": 264,
            "verified": True,
            "local_updates": dict(zip("AB", updates)),
        }, indent=2), encoding="utf-8")
        print("Both boards have identical verified prototype tables.", flush=True)
        for role, board, count in zip("AB", boards, updates):
            stage = f"{role}_shared"
            metrics[stage] = evaluate(board, test, stage, args.local_epochs, count, writer)

    for score in metrics.values():
        matrix = score["confusion_matrix"]
        score["recall"] = {name: matrix[i][i] / sum(matrix[i])
                           for i, name in enumerate(CLASS_NAMES)}
    own_metrics = {}
    for role, labels in (("A", (0, 2)), ("B", (1, 3))):
        own_metrics[role] = {}
        for phase in ("local", "shared"):
            matrix = metrics[f"{role}_{phase}"]["confusion_matrix"]
            count = sum(sum(matrix[k]) for k in labels)
            acc = sum(matrix[k][k] for k in labels) / count
            own_metrics[role][phase] = acc
            print(f"{role}_{phase} own-class accuracy: {acc:.1%}")
            for k, name in enumerate(CLASS_NAMES):
                print(f"  {name}: {metrics[f'{role}_{phase}']['recall'][name]:.1%}")
    (run / "own_class_metrics.json").write_text(json.dumps(own_metrics, indent=2))
    summary = {"method": "prototype_union", "classes": CLASS_NAMES, "local_epochs": args.local_epochs,
               "training_windows": dict(zip("AB", counts)), "test_source": test_source,
               "test_windows": len(test), "results": metrics}
    (run / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for stage, score in metrics.items():
        print(f"{stage}: accuracy {score['accuracy']:.3f}, macro-F1 {score['macro_f1']:.3f}")
    print(f"Results saved in {run}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        raise SystemExit(f"Error: {error}. If a transfer was interrupted, reset both boards before rerunning.") from None
