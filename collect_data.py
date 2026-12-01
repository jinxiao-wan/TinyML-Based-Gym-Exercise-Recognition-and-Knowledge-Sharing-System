"""Interactive Bluetooth LE recorder for the IMU_Capture Arduino sketch."""

import argparse
import asyncio
import csv
from datetime import datetime
from pathlib import Path
import re
import tempfile
import struct
import time

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError


HEADER = ("aX", "aY", "aZ", "gX", "gY", "gZ")
SERVICE_UUID = "dc270001-f567-4aaa-ac21-c53391aa7800"
CONTROL_UUID = "dc270002-f567-4aaa-ac21-c53391aa7800"
SAMPLES_UUID = "dc270003-f567-4aaa-ac21-c53391aa7800"
PACKET = struct.Struct("<I6h")
SILENCE_TIMEOUT = 5


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Enter a positive integer.")
    return value


async def discover():
    return await BleakScanner.discover(
        timeout=4, return_adv=True, service_uuids=[SERVICE_UUID]
    )


async def find_board(device_name):
    devices = await discover()
    matches = [
        device for device, advertisement in devices.values()
        if device.address.lower() == device_name.lower()
        or advertisement.local_name == device_name
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Found {len(matches)} boards matching {device_name}. "
            "Use --list-devices and select one address or give each board a unique name."
        )

    return matches[0]


async def check_connection(device_name):
    device = await find_board(device_name)
    async with BleakClient(device) as board:
        return board.is_connected and board.services.get_service(SERVICE_UUID) is not None


async def capture(device_name, rows, duration, sample_limit):
    device = await find_board(device_name)
    ready = asyncio.Event()
    next_sequence = 0
    missing = 0
    deadline = None
    recording = False

    def limit_reached():
        if deadline is not None:
            return time.monotonic() >= deadline
        return len(rows) >= sample_limit

    def receive(_characteristic, data):
        nonlocal next_sequence, missing
        if not recording or len(data) != PACKET.size or limit_reached():
            return
        sequence, *axes = PACKET.unpack(data)
        gap = (sequence - next_sequence) % (1 << 32)
        if gap >= 1 << 31:
            return  # Ignore stale or duplicate notifications.
        missing += gap
        next_sequence = (sequence + 1) % (1 << 32)
        rows.append([axis / scale for axis, scale in zip(axes, (1000,) * 3 + (10,) * 3)])
        if len(rows) % 100 == 0:
            print(f"\r{len(rows)} samples", end="", flush=True)
        ready.set()

    def disconnected(_client):
        ready.set()

    try:
        async with BleakClient(device, disconnected_callback=disconnected) as board:
            await board.start_notify(SAMPLES_UUID, receive)
            print("Connected. Starting in 3 seconds…", flush=True)
            await asyncio.sleep(3)
            print("Recording now.", flush=True)
            if duration is not None:
                deadline = time.monotonic() + duration
            recording = True
            await board.write_gatt_char(CONTROL_UUID, b"S", response=True)
            while not limit_reached():
                if not board.is_connected:
                    raise RuntimeError("Bluetooth disconnected during the recording.")
                remaining = SILENCE_TIMEOUT if deadline is None else deadline - time.monotonic()
                try:
                    await asyncio.wait_for(ready.wait(), timeout=min(SILENCE_TIMEOUT, remaining))
                except asyncio.TimeoutError:
                    if limit_reached():
                        break
                    raise RuntimeError("No valid IMU samples received for five seconds.") from None
                ready.clear()
            recording = False
            await board.write_gatt_char(CONTROL_UUID, b"X", response=True)
    finally:
        print()
        if missing:
            print(f"Detected {missing} missing BLE samples. Retake before using this file for training.")


def save(rows, directory, label):
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = directory / f"{label}_{timestamp}.csv"
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(HEADER)
        writer.writerows(rows)
    return path


def session(args):
    duration, sample_limit = args.duration, args.samples
    label = args.label
    while True:
        try:
            command = input(
                "\n[Enter to record, restart, reset, limit N, label NAME, quit] > "
            ).strip().split(maxsplit=1)
        except (EOFError, KeyboardInterrupt):
            print()
            return
        action = command[0].lower() if command else ""
        if action == "quit":
            return
        if action == "limit" and len(command) == 2:
            try:
                duration = positive_int(command[1])
                sample_limit = None
                print(f"Time limit: {duration} seconds")
            except (ValueError, argparse.ArgumentTypeError):
                print("Enter a positive number of seconds.")
        elif action == "label" and len(command) == 2:
            if re.fullmatch(r"[A-Za-z0-9_-]+", command[1]):
                label = command[1]
                print(f"Recording label: {label}")
            else:
                print("Use letters, numbers, underscores, or hyphens.")
        elif action == "reset":
            duration, sample_limit = args.duration, args.samples
            label = args.label
            print("Recording settings reset.")
        elif action in {"", "restart"}:
            rows = []
            limit = f"{duration} seconds" if duration is not None else f"{sample_limit} samples"
            print(f"Recording {label}: {limit}. Ctrl+C stops the run.")
            try:
                asyncio.run(capture(args.device, rows, duration, sample_limit))
            except KeyboardInterrupt:
                print("Recording stopped early.")
            except (RuntimeError, BleakError, OSError) as error:
                print(error)
            if rows:
                try:
                    path = save(rows, args.output_dir, label)
                except OSError as error:
                    print(f"Could not save to {args.output_dir}: {error}")
                    path = save(rows, Path(tempfile.mkdtemp(prefix="imu-recording-")), label)
                print(f"Saved {len(rows)} samples to {path.resolve()}")
            else:
                print("No samples collected.")
        else:
            print("Unknown command.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-devices", action="store_true")
    mode.add_argument("--check-ble", action="store_true", help="Check the BLE connection without recording")
    parser.add_argument("--device", default="GymIMU-A", help="BLE name or address from --list-devices")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--duration", type=positive_int, help="Recording time in seconds (default: 60)")
    limits.add_argument("--samples", type=positive_int, help="Stop after this many samples")
    parser.add_argument("--label", default="exercise")
    parser.add_argument("--output-dir", type=Path, default=Path("recordings"))
    args = parser.parse_args()
    if args.duration is None and args.samples is None:
        args.duration = 60
    if args.check_ble:
        try:
            connected = asyncio.run(asyncio.wait_for(check_connection(args.device), timeout=15))
        except (BleakError, OSError, RuntimeError, asyncio.TimeoutError):
            connected = False
        print("BLE successfully connected" if connected else "BLE connection failed")
        raise SystemExit(0 if connected else 1)

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.label):
        parser.error("--label accepts letters, numbers, underscores, and hyphens.")
    try:
        if args.list_devices:
            devices = asyncio.run(discover())
            for device, advertisement in devices.values():
                print(f"{device.address}\t{advertisement.local_name or '(unnamed)'}")
            if not devices:
                print("No GymIMU boards found. Check Bluetooth and board power.")
        else:
            session(args)
    except (BleakError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
