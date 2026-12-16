#!/usr/bin/env python3
"""Resume inference on already-trained HybridLiveMenu boards. Never reset/train/upload."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import sleep
import serial
import federate_cnn_hybrid_live_menu as hybrid
import train_on_device as data
from send_window import expect_reply


def paced_rows(board, command, rows):
    if command != 'PREDICT':
        raise ValueError('This recovery tool only permits prediction')
    board.write(b'PREDICT\n')
    expect_reply(board, 'READY')
    for i, values in enumerate(rows, 1):
        line = ','.join(str(v) for v in values)
        try:
            board.write((line + '\n').encode('ascii'))
            expect_reply(board, 'OK')
        except (RuntimeError, OSError) as exc:
            raise RuntimeError(f'IMU row {i}/119, sent {line!r}: {exc}') from exc
        sleep(0.003)


def test_csv(boards, folder):
    train, _, test = data.split_windows(data.load_windows(folder, data.PEOPLE))
    run = Path('model_output') / datetime.now().strftime('hybrid_resume_%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True)
    results = {}
    original = data.send_rows
    data.send_rows = paced_rows
    try:
        with (run / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['stage','epoch','file','start_row','label','prediction',*data.CLASS_NAMES])
            for role, board in boards.items():
                updates = sum(w[2] in hybrid.LABELS[role] for w in train)
                print(f'Board {role}: testing {len(test)} windows; expecting Update {updates}', flush=True)
                # evaluate checks the update count after each PREDICT, never trains.
                results[role] = hybrid.score(board, test, f'{role}_proto_shared', 1, updates, writer, role)
                print(f'Board {role}: accuracy {results[role]["accuracy"]:.2%}', flush=True)
                f.flush()
    finally:
        data.send_rows = original
        (run / 'metrics.json').write_text(json.dumps({'complete':len(results)==2,'results':results,'test_windows':len(test),'mode':'inference_only'}, indent=2))
        print(f'Recovery results: {run}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port-a', default='/dev/cu.usbmodem11101')
    p.add_argument('--port-b', default='/dev/cu.usbmodem11201')
    p.add_argument('--data', type=Path, default=Path('recordings'))
    args = p.parse_args()
    if args.port_a == args.port_b:
        p.error('Choose two different ports')
    with serial.Serial(args.port_a, 115200, timeout=5, write_timeout=5) as a, serial.Serial(args.port_b, 115200, timeout=5, write_timeout=5) as b:
        boards = {'A': a, 'B': b}
        sleep(0.5)
        for board in boards.values():
            board.reset_input_buffer()
        print('No CNN RESET or training commands will be sent.', flush=True)
        print('Choose live first to check whether the shared model is still in RAM.', flush=True)
        while True:
            mode = input('Test mode [L=live, T=CSV, q=quit]: ').strip().upper()
            if mode == 'Q': return
            if mode == 'L':
                try:
                    hybrid.live_menu(boards)
                except (RuntimeError, OSError) as exc:
                    print(f'Live failed: {exc}. Do not reset the other board.', flush=True)
            elif mode == 'T':
                try:
                    test_csv(boards, args.data)
                except (RuntimeError, OSError, ValueError) as exc:
                    print(f'CSV failed: {exc}. No training or reset performed.', flush=True)
                    print('If serial framing is uncertain, exit and inspect before sending further commands.', flush=True)
                    return

if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, EOFError, KeyboardInterrupt) as exc:
        print(f'Stopped: {exc}')
