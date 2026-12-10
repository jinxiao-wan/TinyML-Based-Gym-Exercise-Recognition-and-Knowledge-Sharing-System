"""Train two Arduino CNNs locally and share their parameters over BLE."""

import argparse
import asyncio
import csv
import json
import struct
from contextlib import AsyncExitStack
from datetime import datetime
from pathlib import Path
from random import Random
from time import sleep

import serial
from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError

from send_window import expect_reply, send_rows
from train_on_device import (
    CLASS_NAMES, PEOPLE, SEED, check_update_count, evaluate, load_windows,
    parse_values, split_windows,
)

SERVICE = "dc280001-f567-4aaa-ac21-c53391aa7800"
REQUEST = "dc280002-f567-4aaa-ac21-c53391aa7800"
REPLY = "dc280003-f567-4aaa-ac21-c53391aa7800"
NAMES = ("GymCNN-A", "GymCNN-B")
PARAMETERS = 3060
CHUNK = struct.Struct("<4f")


async def request(client, op, index=0, payload=b""):
    header = struct.pack("<cH", op, index)
    await asyncio.wait_for(client.write_gatt_char(REQUEST, header + payload, response=True), 5)
    deadline = asyncio.get_running_loop().time() + 5
    while asyncio.get_running_loop().time() < deadline:
        reply = bytes(await asyncio.wait_for(client.read_gatt_char(REPLY), 5))
        if reply[:3] == header:
            if len(reply) != (19 if op in (b"R", b"S") else 3):
                raise RuntimeError(f"Invalid BLE reply for {op!r} at parameter {index}.")
            return reply[3:]
        if reply[:3] == b"E" + header[1:]:
            raise RuntimeError(f"Board rejected BLE command {op!r} at parameter {index}.")
        await asyncio.sleep(0.01)
    raise RuntimeError(f"No BLE reply for {op!r} at parameter {index}.")


async def read_model(client, staged=False):
    op = b"S" if staged else b"R"
    parts = []
    for index in range(0, PARAMETERS, 4):
        parts.append(await request(client, op, index))
    return b"".join(parts)


async def share_models(counts):
    devices = await BleakScanner.discover(
        timeout=6, return_adv=True, service_uuids=[SERVICE]
    )
    selected = []
    for name in NAMES:
        matches = [device for device, ad in devices.values() if ad.local_name == name]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one {name} via BLE, found {len(matches)}.")
        selected.append(matches[0])

    async with AsyncExitStack() as stack:
        clients = []
        for device in selected:
            clients.append(await stack.enter_async_context(BleakClient(device, timeout=15)))

        models = []
        for name, client in zip(NAMES, clients):
            print(f"Reading {name} parameters over BLE...", flush=True)
            data = await read_model(client)
            models.append(struct.unpack(f"<{PARAMETERS}f", data))
        total = sum(counts)
        shared = [(counts[0] * a + counts[1] * b) / total for a, b in zip(*models)]
        packed = struct.pack(f"<{PARAMETERS}f", *shared)

        # Verify both staged models before either board replaces its local model.
        for name, client in zip(NAMES, clients):
            print(f"Staging shared parameters on {name}...", flush=True)
            await request(client, b"B")
            for index in range(0, PARAMETERS, 4):
                await request(client, b"W", index, packed[4 * index:4 * index + CHUNK.size])
            if await read_model(client, staged=True) != packed:
                raise RuntimeError(f"Staged model verification failed on {name}.")
        for client in clients:
            await request(client, b"C")
        for name, client in zip(NAMES, clients):
            if await read_model(client) != packed:
                raise RuntimeError(f"Installed model verification failed on {name}.")

    return {"a": models[0], "b": models[1], "shared": struct.unpack(f"<{PARAMETERS}f", packed)}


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

    run = Path("model_output") / datetime.now().strftime("federated_cnn_%Y%m%d_%H%M%S_%f")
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
            expect_reply(board, "CNN READY")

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
        for role, board in zip("AB", boards):
            board.write(f"BLE {role}\n".encode("ascii"))
            expect_reply(board, "BLE READY")

        parameters = asyncio.run(share_models(counts))
        (run / "models.json").write_text(json.dumps(parameters), encoding="utf-8")
        for role, board, count in zip("AB", boards, updates):
            stage = f"{role}_shared"
            metrics[stage] = evaluate(board, test, stage, args.local_epochs, count, writer)

    for score in metrics.values():
        matrix = score["confusion_matrix"]
        score["recall"] = {name: matrix[i][i] / sum(matrix[i])
                           for i, name in enumerate(CLASS_NAMES)}
    summary = {"classes": CLASS_NAMES, "local_epochs": args.local_epochs,
               "training_windows": dict(zip("AB", counts)), "test_source": test_source,
               "test_windows": len(test), "results": metrics}
    (run / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for stage, score in metrics.items():
        print(f"{stage}: accuracy {score['accuracy']:.3f}, macro-F1 {score['macro_f1']:.3f}")
    print(f"Results saved in {run}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, BleakError, TimeoutError) as error:
        raise SystemExit(f"Error: {error}. If a transfer was interrupted, reset both boards before rerunning.") from None
