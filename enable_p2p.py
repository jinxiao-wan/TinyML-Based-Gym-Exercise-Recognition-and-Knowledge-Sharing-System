#!/usr/bin/env python3
"""Create a peer-to-peer variant of the Gym CNN project without changing originals.
Run from the downloaded repository root: python3 enable_p2p.py
"""
from pathlib import Path
import sys

HEADER = r'''#pragma once
// Direct Arduino-to-Arduino FedAvg extension for ExerciseCNN.
// Included after the existing pollModelBle() definition.
static bool p2pRadioReady = false;

// Request/response uses the original 19-byte wire protocol.
static bool p2pRequest(BLECharacteristic &req, BLECharacteristic &rep,
                       uint8_t op, int index, const void *payload,
                       int payloadLen, uint8_t *response, int expectedLen) {
  uint8_t packet[19] = {op, uint8_t(index), uint8_t(index >> 8)};
  if (payloadLen) memcpy(packet + 3, payload, payloadLen);
  if (!req.writeValue(packet, 3 + payloadLen, true)) return false;
  const unsigned long start = millis();
  while (millis() - start < 5000UL) {
    BLE.poll();
    int n = rep.readValue(response, 19);
    if (n >= 3 && response[1] == packet[1] && response[2] == packet[2]) {
      if (response[0] == 'E') return false;
      if (response[0] == op && n == expectedLen) return true;
    }
    delay(10);
  }
  return false;
}

static bool p2pAggregate(BLEDevice &peer) {
  BLECharacteristic req = peer.characteristic("dc280002-f567-4aaa-ac21-c53391aa7800");
  BLECharacteristic rep = peer.characteristic("dc280003-f567-4aaa-ac21-c53391aa7800");
  if (!req || !rep || !req.canWrite() || !rep.canRead()) return false;
  uint8_t reply[19];
  if (!p2pRequest(req, rep, 'N', 0, nullptr, 0, reply, 7)) return false;
  uint32_t remoteUpdates;
  memcpy(&remoteUpdates, reply + 3, sizeof(remoteUpdates));
  if (!updates || !remoteUpdates) return false;
  // The original experiment uses the same epoch count for both boards,
  // so local SGD update counts are proportional to local window counts.
  const double total = double(updates) + double(remoteUpdates);
  const uint8_t *local = reinterpret_cast<const uint8_t *>(&model);
  // Stage all aggregated parameters in the existing RAM buffer.
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    float a[CHUNK], b[CHUNK];
    memcpy(a, local + i * sizeof(float), sizeof(a));
    memcpy(b, reply + 3, sizeof(b));
    for (int j = 0; j < CHUNK; ++j) {
      const float v = float((double(updates)*a[j] + double(remoteUpdates)*b[j])/total);
      if (!isfinite(v)) return false;
      incomingModel[i+j] = v;
    }
  }
  if (!p2pRequest(req, rep, 'B', 0, nullptr, 0, reply, 3)) return false;
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'W', i, incomingModel+i, CHUNK*sizeof(float), reply, 3)) return false;
  }
  // Verify all staged bytes on B before committing.
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'S', i, nullptr, 0, reply, 19)) return false;
    if (memcmp(reply+3, incomingModel+i, CHUNK*sizeof(float))) return false;
  }
  if (!p2pRequest(req, rep, 'C', 0, nullptr, 0, reply, 3)) return false;
  // Verify B's installed model before committing A.
  for (int i = 0; i < PARAMETERS; i += CHUNK) {
    if (!p2pRequest(req, rep, 'R', i, nullptr, 0, reply, 19)) return false;
    if (memcmp(reply+3, incomingModel+i, CHUNK*sizeof(float))) return false;
  }
  memcpy(&model, incomingModel, sizeof(model));
  return true;
}

static bool p2pShare() {
  if (bleStarted || !updates) return false;
  if (!p2pRadioReady) {
    if (!BLE.begin()) return false;
    p2pRadioReady = true;
  }
  BLE.scanForName("GymCNN-B");
  const unsigned long start = millis();
  while (millis() - start < 20000UL) {
    BLE.poll();
    BLEDevice peer = BLE.available();
    if (!peer) { delay(10); continue; }
    BLE.stopScan();
    if (!peer.connect()) return false;
    const bool ok = peer.discoverAttributes() && p2pAggregate(peer);
    peer.disconnect();
    return ok;
  }
  BLE.stopScan();
  return false;
}
'''


def replace_once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'Expected exactly one occurrence of {old[:90]!r}; repository version differs.')
    return src.replace(old, new, 1)


def patch_sketch(src):
    anchor = "  if (length == 3 && op == 'B' && index == 0) {"
    src = replace_once(src, anchor, '''  if (length == 3 && op == 'N' && index == 0) {
    const uint32_t count = static_cast<uint32_t>(updates);
    memcpy(reply + 3, &count, sizeof(count));
    replyLength = 7;
  } else if (length == 3 && op == 'B' && index == 0) {''')
    src = replace_once(src, 'void setup() {', '#include "p2p_fedavg.h"\n\nvoid setup() {')
    anchor = '  if (command == "BLE A" || command == "BLE B") {'
    src = replace_once(src, anchor, '''  if (command == "P2P SHARE") {
    Serial.println(p2pShare() ? "P2P OK" : "ERROR: P2P failed; reset both boards before rerun");
    return;
  }
  if (command == "BLE A" || command == "BLE B") {''')
    return src


def patch_python(src):
    for line in ('import asyncio\n', 'import struct\n', 'from contextlib import AsyncExitStack\n',
                 'from bleak import BleakClient, BleakScanner\n', 'from bleak.exc import BleakError\n'):
        src = replace_once(src, line, '')
    start = src.index('SERVICE = ')
    end = src.index('def train(', start)
    src = src[:start] + src[end:]
    start = src.index('        for role, board in zip("AB", boards):')
    end = src.index('        for role, board, count in zip(', start)
    src = src[:start] + '''        board_b.write(b"BLE B\\n")
        expect_reply(board_b, "BLE READY")
        print("Board A -> Board B: direct BLE FedAvg (no PC Bluetooth)", flush=True)
        old_timeout = board_a.timeout
        try:
            board_a.timeout = 900
            board_a.write(b"P2P SHARE\\n")
            expect_reply(board_a, "P2P OK")
        finally:
            board_a.timeout = old_timeout
        (run / "p2p_transfer.json").write_text(json.dumps({
            "transport": "Arduino-to-Arduino BLE",
            "aggregator": "Board A",
            "verified": True,
            "local_updates": dict(zip("AB", updates)),
        }, indent=2), encoding="utf-8")
        print("Both boards have identical verified model weights.", flush=True)
''' + src[end:]
    src = replace_once(src, 'RuntimeError, BleakError, TimeoutError', 'RuntimeError, TimeoutError')
    src = replace_once(src, 'federated_cnn_%Y', 'federated_cnn_p2p_%Y')
    compile(src, 'federate_cnn_p2p.py', 'exec')
    return src


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    original = root / 'sketches' / 'ExerciseCNN' / 'ExerciseCNN.ino'
    original_py = root / 'federate_cnn.py'
    sketch = patch_sketch(original.read_text(encoding='utf-8'))
    python = patch_python(original_py.read_text(encoding='utf-8'))
    output = root / 'sketches' / 'ExerciseCNN_P2P'
    py_output = root / 'federate_cnn_p2p.py'
    if output.exists() or py_output.exists():
        raise ValueError('P2P output already exists. Move it away first to avoid overwriting your work.')
    output.mkdir()
    (output / 'ExerciseCNN_P2P.ino').write_text(sketch, encoding='utf-8')
    (output / 'p2p_fedavg.h').write_text(HEADER, encoding='utf-8')
    py_output.write_text(python, encoding='utf-8')
    print('Created:', output / 'ExerciseCNN_P2P.ino')
    print('Created:', output / 'p2p_fedavg.h')
    print('Created:', py_output)
    print('Original files are unchanged.')

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, SyntaxError) as e:
        raise SystemExit(f'ERROR: {e}') from None
