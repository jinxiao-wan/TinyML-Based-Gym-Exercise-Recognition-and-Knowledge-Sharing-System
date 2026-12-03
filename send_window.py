"""Send one labeled IMU window to the OnDeviceLearningCheck sketch."""

import csv
from itertools import islice
from math import isfinite
from pathlib import Path
from time import sleep

import serial

PORT = "COM5"
CSV_FILE = Path("recordings/bicep_curl.csv")
LABEL = 2  # 0 bench press, 1 overhead press, 2 bicep curl, 3 lateral raise
START_ROW = 0  # Number of data rows to skip after the header

WINDOW_SIZE = 119
AXES = ("aX", "aY", "aZ", "gX", "gY", "gZ")


def load_window():
    with CSV_FILE.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        missing = [axis for axis in AXES if axis not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{CSV_FILE} is missing columns: {', '.join(missing)}")

        rows = []
        selected = islice(reader, START_ROW, START_ROW + WINDOW_SIZE)
        for row_number, row in enumerate(selected, start=START_ROW + 1):
            try:
                values = [float(row[axis]) for axis in AXES]
            except (TypeError, ValueError):
                raise ValueError(f"Data row {row_number} has an invalid IMU value.") from None
            if not all(isfinite(value) for value in values):
                raise ValueError(f"Data row {row_number} has a non-finite IMU value.")
            rows.append(values)

    if len(rows) != WINDOW_SIZE:
        raise ValueError(
            f"Need {WINDOW_SIZE} rows after skipping {START_ROW}, but found {len(rows)}."
        )
    return rows


def read_reply(board):
    reply = board.readline().decode("utf-8", errors="replace").strip()
    if not reply:
        raise RuntimeError("Arduino did not reply. Check the COM port and uploaded sketch.")
    if reply.startswith("ERROR:"):
        raise RuntimeError(reply)
    return reply


def expect_reply(board, expected):
    reply = read_reply(board)
    if reply != expected:
        raise RuntimeError(f"Expected {expected!r}, but the Arduino sent {reply!r}.")


def main():
    if LABEL not in range(4):
        raise ValueError("LABEL must be 0, 1, 2, or 3.")
    if START_ROW < 0:
        raise ValueError("START_ROW must be zero or greater.")

    rows = load_window()
    with serial.Serial(PORT, 115200, timeout=5, write_timeout=5) as board:
        sleep(2)
        board.reset_input_buffer()
        board.write(f"{LABEL}\n".encode("ascii"))
        expect_reply(board, "READY")

        for values in rows:
            line = ",".join(str(value) for value in values)
            board.write(f"{line}\n".encode("ascii"))
            expect_reply(board, "OK")

        for expected in ("Features", "Before", "After"):
            reply = read_reply(board)
            if not reply.startswith(expected + " "):
                raise RuntimeError(f"Expected {expected!r}, but the Arduino sent {reply!r}.")
            print(reply)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Error: {error}") from None
