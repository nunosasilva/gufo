#!/usr/bin/env python3
"""The real prompt and chat entry points resolve --kv-dtype before model load.

A minimal qwen4exp GGUF claims the Qwen4 provider, so the CLI reaches the
driver with the option delivered. An unknown --kv-dtype must be refused by
the driver's option validation; a valid one must reach Model::Load (and fail
there on the fixture's missing metadata, not on the option)."""
import pathlib
import struct
import subprocess
import sys
import tempfile

binary = sys.argv[1]
OPTION_ERROR = (
    "Qwen4-35B-A3B: --kv-dtype: unknown --kv-dtype 'q4_0': expected f16, q8_0 or q6_0"
)
LOAD_FAILED = "Qwen4-35B-A3B load failed:"


def write_fixture(path):
    data = bytearray()

    def pod(fmt, *values):
        data.extend(struct.pack("<" + fmt, *values))

    def text(value):
        encoded = value.encode()
        pod("Q", len(encoded))
        data.extend(encoded)

    pod("I", 0x46554747)
    pod("I", 3)
    pod("Q", 0)
    pod("Q", 3)
    text("general.architecture")
    pod("I", 8)
    text("qwen4exp")
    text("qwen4exp.embedding_length")
    pod("I", 4)
    pod("I", 2048)
    text("qwen4exp.block_count")
    pod("I", 4)
    pod("I", 1)
    while len(data) % 32:
        data.append(0)
    path.write_bytes(data)


def run(command, model, kv_dtype):
    return subprocess.run(
        [binary, command, "--model", str(model), "--kv-dtype", kv_dtype, *extra(command)],
        text=True,
        capture_output=True,
        timeout=60,
    )


def extra(command):
    return ["--raw", "--prompt", "hi", "--max-tokens", "1"] if command == "prompt" else []


with tempfile.TemporaryDirectory() as temporary:
    model = pathlib.Path(temporary) / "qwen4-fixture.gguf"
    write_fixture(model)
    for command in ("prompt", "chat"):
        refused = run(command, model, "q4_0")
        combined = refused.stdout + refused.stderr
        if refused.returncode != 1 or OPTION_ERROR not in combined:
            raise AssertionError(
                f"{command} did not refuse an unknown --kv-dtype before load:\n{combined}"
            )
        if LOAD_FAILED in combined:
            raise AssertionError(f"{command} reached model load for an unknown --kv-dtype:\n{combined}")

        for valid in ("q8_0", "q6_0"):
            reached = run(command, model, valid)
            combined = reached.stdout + reached.stderr
            if reached.returncode != 1 or LOAD_FAILED not in combined:
                raise AssertionError(
                    f"{command} did not reach model load with --kv-dtype {valid}:\n{combined}"
                )
            if OPTION_ERROR in combined:
                raise AssertionError(
                    f"{command} refused a valid --kv-dtype {valid}:\n{combined}"
                )
    print("prompt/chat resolve --kv-dtype before model load")
