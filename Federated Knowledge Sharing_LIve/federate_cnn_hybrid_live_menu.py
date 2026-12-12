#!/usr/bin/env python3
"""Hybrid on-device CNN SGD, multi-round direct BLE FedAvg, then prototype union."""
import argparse
import csv
import json
from datetime import datetime
from math import log
from pathlib import Path
from random import Random
from time import monotonic, sleep
import serial
from send_window import expect_reply, send_rows
from train_on_device import (CLASS_NAMES, PEOPLE, SEED, check_update_count,
                             evaluate, load_windows, parse_values, split_windows)

LABELS = {"A": (0, 2), "B": (1, 3)}


def command(board, text, reply):
    board.write((text + "\n").encode("ascii"))
    expect_reply(board, reply)


def train(board, windows, epochs, updates, rng, role, phase, history):
    # Cumulative update counts remain proportional to sample counts because
    # both boards perform the same number of local passes in each round.
    for epoch in range(1, epochs + 1):
        rng.shuffle(windows)
        correct = 0
        loss = 0.0
        for _, _, label, rows in windows:
            send_rows(board, str(label), rows)
            before = parse_values(board, "Before", 4)
            parse_values(board, "After", 4)
            correct += int(max(range(4), key=before.__getitem__) == label)
            loss -= log(max(before[label], 1e-12))
            updates += 1
            check_update_count(board, updates)
        record = dict(phase=phase, board=role, epoch=epoch, updates=updates,
                      online_accuracy=correct / len(windows), online_loss=loss / len(windows))
        history.append(record)
        print(f"{phase} | Board {role}: epoch {epoch}/{epochs} complete", flush=True)
    return updates


def score(board, windows, name, epoch, updates, writer, role):
    result = evaluate(board, windows, name, epoch, updates, writer)
    matrix = result["confusion_matrix"]
    result["recall"] = {n: matrix[k][k] / sum(matrix[k]) if sum(matrix[k]) else None
                        for k, n in enumerate(CLASS_NAMES)}
    labels = LABELS[role]
    for key, selected in (("own_class_accuracy", labels),
                          ("peer_class_accuracy", tuple(k for k in range(4) if k not in labels))):
        count = sum(sum(matrix[k]) for k in selected)
        result[key] = sum(matrix[k][k] for k in selected) / count if count else None

    return result


def share(a, b, phase, transfer):
    # The PC sends only trigger commands; weights/prototypes travel over board-to-board BLE.
    command(b, "BLE B", "BLE READY")
    print(f"{phase}: direct Arduino-to-Arduino BLE sharing", flush=True)
    old = a.timeout
    start = monotonic()
    try:
        a.timeout = 900
        command(a, "P2P SHARE", "P2P OK")
    finally:
        a.timeout = old
    transfer.append(dict(phase=phase, verified=True,
                         elapsed_seconds=monotonic() - start,
                         parameter_table_bytes=528 if phase == "prototype" else 12240))
    print(f"{phase}: shared parameters verified on both boards", flush=True)
    sleep(0.5)


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def live_menu(boards):
    print("\nLive controls: A / B = start; Ctrl+C = stop; q = quit.", flush=True)
    while True:
        try:
            role = input("Live board [A/B/q]: ").strip().upper()
        except (KeyboardInterrupt, EOFError):
            print(); return
        if role == "Q": return
        if role not in boards: continue
        board = boards[role]
        old = board.timeout
        started = False
        try:
            board.timeout = 5
            command(board, "LIVE START", "LIVE READY")
            started = True
            board.timeout = 0.3
            print(f"Board {role}: live started. Ctrl+C to stop.", flush=True)
            while True:
                line = board.readline().decode("utf-8", errors="replace").strip()
                if line: print(f"{role}: {line}", flush=True)
        except KeyboardInterrupt:
            print("\nStopping live...", flush=True)
        finally:
            if started:
                try:
                    board.write(b"LIVE STOP\n")
                    deadline = monotonic() + 5
                    while monotonic() < deadline:
                        if board.readline().decode("utf-8", errors="replace").strip() == "LIVE STOPPED":
                            print(f"Board {role}: LIVE STOPPED", flush=True)
                            break
                    else:
                        raise RuntimeError("No LIVE STOPPED reply; close monitor and check board")
                finally:
                    board.timeout = old
            else:
                board.timeout = old


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port-a", required=True)
    p.add_argument("--port-b", required=True)
    p.add_argument("--data", type=Path, default=Path("recordings"))
    p.add_argument("--fresh-test", type=Path)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--live-menu", action="store_true", help="Keep serial open for optional live testing after CSV results")
    args = p.parse_args()
    if args.rounds < 1 or args.local_epochs < 1 or args.port_a == args.port_b:
        p.error("Use different ports, positive rounds and positive local epochs.")
    all_train, validation, test = split_windows(load_windows(args.data, PEOPLE))
    if args.fresh_test:
        test = load_windows(args.fresh_test, ("fresh",))
    for name, split in (("train", all_train), ("validation", validation), ("test", test)):
        if set(w[2] for w in split) != set(range(4)):
            raise ValueError(f"{name} must contain all four exercise classes")
    partitions = {r: [w for w in all_train if w[2] in labels] for r, labels in LABELS.items()}
    run = Path("model_output") / datetime.now().strftime("hybrid_cnn_p2p_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True)
    print(f"Training windows: A {len(partitions['A'])}, B {len(partitions['B'])}. "
          f"Validation: {len(validation)}. Test: {len(test)}. Output: {run}", flush=True)
    result = {"classes": CLASS_NAMES, "rounds": args.rounds, "local_epochs": args.local_epochs,
              "training_windows": {r: len(w) for r, w in partitions.items()},
              "test_source": "fresh" if args.fresh_test else "window_split", "test_windows": len(test),
              "results": {}, "validation": {}, "complete": False}
    history, transfers = [], []
    rng = {r: Random(SEED) for r in LABELS}
    updates = dict(A=0, B=0)
    metrics = result["results"]

    def checkpoint():
        save(run / "metrics.json", result)
        save(run / "training_history.json", history)
        save(run / "p2p_transfer.json", transfers)

    try:
        with serial.Serial(args.port_a, 115200, timeout=5, write_timeout=5) as a, \
             serial.Serial(args.port_b, 115200, timeout=5, write_timeout=5) as b, \
             (run / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
            boards = {"A": a, "B": b}
            sleep(2)
            for board in boards.values():
                board.reset_input_buffer()
                command(board, "CNN RESET", "HYBRID CNN READY")
            writer = csv.writer(file)
            writer.writerow(["stage", "epoch", "file", "start_row", "label", "prediction", *CLASS_NAMES])
            for rnd in range(1, args.rounds + 1):
                print(f"\n=== CNN FedAvg round {rnd}/{args.rounds} ===", flush=True)
                for r, board in boards.items():
                    updates[r] = train(board, partitions[r], args.local_epochs, updates[r], rng[r],
                                       r, f"cnn_round_{rnd}", history)
                    if rnd == 1:
                        stage = f"{r}_cnn_local"
                        metrics[stage] = score(board, test, stage, rnd, updates[r], writer, r)
                share(a, b, f"fedavg_round_{rnd}", transfers)
                for r, board in boards.items():
                    stage = f"{r}_round_{rnd}_validation"
                    result["validation"][stage] = score(board, validation, stage, rnd, updates[r], writer, r)
                file.flush()
                checkpoint()
            for r, board in boards.items():
                stage = f"{r}_cnn_shared"
                metrics[stage] = score(board, test, stage, args.rounds, updates[r], writer, r)
            file.flush()
            checkpoint()

            print("\n=== Prototype stage: freeze the federated-trained CNN ===", flush=True)
            for r, board in boards.items():
                command(board, "HYBRID PROTO", "HYBRID PROTO READY")
                updates[r] = train(board, partitions[r], 1, 0, rng[r], r, "prototype", history)
                stage = f"{r}_proto_local"
                metrics[stage] = score(board, test, stage, 1, updates[r], writer, r)
            file.flush()
            checkpoint()
            share(a, b, "prototype", transfers)
            for r, board in boards.items():
                stage = f"{r}_proto_shared"
                metrics[stage] = score(board, test, stage, 1, updates[r], writer, r)
            result["complete"] = True
            file.flush()
            if args.live_menu:
                checkpoint()
                print("\nFour-class test accuracy (before first sharing vs. after final sharing):", flush=True)
                for r in ("A", "B"):
                    before = metrics[f"{r}_cnn_local"]["accuracy"]
                    after = metrics[f"{r}_proto_shared"]["accuracy"]
                    print(f"Board {r}: {before:.1%} -> {after:.1%}", flush=True)
                print(f"Results saved in {run}", flush=True)
                live_menu(boards)
                return
    finally:
        checkpoint()
    print("\nFour-class test accuracy (before first sharing vs. after final sharing):", flush=True)
    for r in ("A", "B"):
        before = metrics[f"{r}_cnn_local"]["accuracy"]
        after = metrics[f"{r}_proto_shared"]["accuracy"]
        print(f"Board {r}: {before:.1%} -> {after:.1%}", flush=True)
    print(f"Results saved in {run}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
        raise SystemExit(f"Error: {error}. Reset both boards before rerunning.") from None
