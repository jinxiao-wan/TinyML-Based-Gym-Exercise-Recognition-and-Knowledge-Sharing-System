"""Interactive USB-serial recorder for the IMU_Capture Arduino sketch."""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import re
import time

import serial
from serial.tools import list_ports


HEADER = ("aX", "aY", "aZ", "gX", "gY", "gZ")
BAUD_RATE = 115200
SILENCE_TIMEOUT = 5


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter a positive sample count.")
    return value


def acknowledge(board, command, expected):
    board.write(command)
    deadline = time.monotonic() + SILENCE_TIMEOUT
    while time.monotonic() < deadline:
        message = board.readline().strip()
        if message == expected:
            return
        if message.startswith(b"ERROR:"):
            raise RuntimeError(message.decode("ascii", errors="replace"))
    raise RuntimeError(f"No {expected.decode()} reply. Check the port and sketch.")


def capture(board, rows, limit):
    try:
        acknowledge(board, b"X", b"STOPPED")
        acknowledge(board, b"S", b"STARTED")
        deadline = time.monotonic() + SILENCE_TIMEOUT
        while len(rows) < limit:
            raw = board.readline()
            try:
                fields = raw.decode("ascii").strip().split(",")
                valid = len(fields) == len(HEADER) and all(
                    math.isfinite(float(value)) for value in fields
                )
            except (UnicodeDecodeError, ValueError):
                valid = False
            if valid and raw.endswith(b"\n"):
                rows.append(fields)
                deadline = time.monotonic() + SILENCE_TIMEOUT
                if len(rows) % 100 == 0 or len(rows) == limit:
                    print(f"\r{len(rows)}/{limit} samples", end="", flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError("No valid IMU samples received for five seconds.")
    finally:
        try:
            board.write(b"X")
        except serial.SerialException as error:
            print(f"\nCould not stop the Arduino stream: {error}")
        print()


def save(rows, directory, label):
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{label}_{timestamp}.csv"
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def session(board, args):
    rows = []
    saved = True
    limit = args.samples
    label = args.label
    while True:
        try:
            command = input(
                "\n[start, restart, reset, limit N, label NAME, save, quit] > "
            ).strip().split(maxsplit=1)
        except EOFError:
            if not saved:
                path = save(rows, args.output_dir, label)
                print(f"\nSaved {len(rows)} samples to {path.resolve()} before exiting.")
            return
        except KeyboardInterrupt:
            print()
            command = ["quit"]
        if not command:
            continue
        action = command[0].lower()
        if action == "limit" and len(command) == 2:
            try:
                limit = positive_int(command[1])
                print(f"Sample limit: {limit}")
            except (ValueError, argparse.ArgumentTypeError):
                print("Enter a positive sample count.")
        elif action == "label" and len(command) == 2:
            if not saved:
                print("Save or reset this recording before changing its label.")
            elif re.fullmatch(r"[A-Za-z0-9_-]+", command[1]):
                label = command[1]
            else:
                print("Use letters, numbers, underscores, or hyphens.")
        elif action in {"start", "restart", "reset", "quit"}:
            if not saved and rows:
                if action == "start":
                    print("Save the current recording or use restart to replace it.")
                    continue
                try:
                    confirmed = input("Discard unsaved samples? [y/N] ").lower() == "y"
                except (EOFError, KeyboardInterrupt):
                    return
                if not confirmed:
                    continue
            if action == "quit":
                return
            rows.clear()
            saved = True
            if action != "reset":
                print(f"Recording {label}: {limit} samples. Ctrl+C stops the run.")
                try:
                    capture(board, rows, limit)
                except KeyboardInterrupt:
                    print("Recording stopped.")
                except (RuntimeError, serial.SerialException) as error:
                    print(error)
                saved = not rows
                print(f"{len(rows)} samples buffered. Type save to write the CSV.")
        elif action == "save":
            if not rows or saved:
                print("No unsaved recording.")
                continue
            try:
                path = save(rows, args.output_dir, label)
            except OSError as error:
                print(f"Could not save: {error}")
            else:
                saved = True
                print(f"Saved {len(rows)} samples to {path.resolve()}")
        else:
            print("Unknown command.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-ports", action="store_true")
    parser.add_argument("--port", help="COM5 on Windows or /dev/ttyACM0 on Linux")
    parser.add_argument("--samples", type=positive_int, default=1000)
    parser.add_argument("--label", default="exercise")
    parser.add_argument("--output-dir", type=Path, default=Path("recordings"))
    args = parser.parse_args()
    if args.list_ports:
        for port in list_ports.comports():
            print(f"{port.device}\t{port.description}")
        return
    if not args.port:
        parser.error("--port is required to record. Use --list-ports to find it.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("--label accepts letters, numbers, underscores, and hyphens.")
    try:
        with serial.Serial(args.port, BAUD_RATE, timeout=0.25, write_timeout=2) as board:
            time.sleep(1)
            session(board, args)
    except serial.SerialException as error:
        parser.exit(1, f"Serial connection failed: {error}\n")
    except OSError as error:
        parser.exit(1, f"Could not save recording: {error}\n")


if __name__ == "__main__":
    main()
