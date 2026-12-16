"""Shared serial protocol for on-device training and inference."""

WINDOW_SIZE = 119
AXES = ("aX", "aY", "aZ", "gX", "gY", "gZ")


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


def send_rows(board, command, rows):
    board.write(f"{command}\n".encode("ascii"))
    expect_reply(board, "READY")
    for values in rows:
        line = ",".join(str(value) for value in values)
        board.write(f"{line}\n".encode("ascii"))
        expect_reply(board, "OK")
