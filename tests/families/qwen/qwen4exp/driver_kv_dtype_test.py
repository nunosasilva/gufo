#!/usr/bin/env python3
"""The real prompt, chat, serve and bench entry points resolve --kv-dtype.

A minimal qwen4exp GGUF claims the Qwen4 provider, so the CLI reaches the
driver with the option delivered. An unknown --kv-dtype must be refused by
the driver's option validation; a valid one must reach Model::Load (and fail
there on the fixture's missing metadata, not on the option)."""
import os
import pathlib
import struct
import subprocess
import sys
import tempfile

binary = sys.argv[1]
OPTION_ERROR = (
    "--kv-dtype: unknown --kv-dtype 'q4_0': expected f16, q8_0 or q6_0"
)
LOAD_FAILED = {
    "prompt": "Qwen4-35B-A3B load failed:",
    "chat": "Qwen4-35B-A3B load failed:",
    "serve llm": "Failed to load Qwen4-35B-A3B model:",
    "bench": "Error creating Qwen4-35B-A3B model:",
}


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
    pod("Q", 4)
    text("general.architecture")
    pod("I", 8)
    text("qwen4exp")
    text("qwen4exp.embedding_length")
    pod("I", 4)
    pod("I", 2048)
    text("qwen4exp.block_count")
    pod("I", 4)
    pod("I", 1)
    text("qwen4exp.context_length")
    pod("I", 4)
    pod("I", 8192)
    while len(data) % 32:
        data.append(0)
    path.write_bytes(data)


def run(command, model, kv_dtype):
    args = [binary, *command.split(), "--model", str(model), "--kv-dtype", kv_dtype]
    return subprocess.run(
        args + extra(command),
        text=True,
        capture_output=True,
        timeout=60,
    )


def extra(command):
    if command == "prompt":
        return ["--raw", "--prompt", "hi", "--max-tokens", "1"]
    if command == "serve llm":
        return ["--no-download"]
    return []


with tempfile.TemporaryDirectory() as temporary:
    model = pathlib.Path(temporary) / "qwen4-fixture.gguf"
    write_fixture(model)
    for command in ("prompt", "chat", "serve llm", "bench"):
        refused = run(command, model, "q4_0")
        combined = refused.stdout + refused.stderr
        if refused.returncode != 1 or OPTION_ERROR not in combined:
            raise AssertionError(
                f"{command} did not refuse an unknown --kv-dtype before load:\n{combined}"
            )
        if LOAD_FAILED[command] in combined:
            raise AssertionError(f"{command} reached model load for an unknown --kv-dtype:\n{combined}")

        for valid in ("q8_0", "q6_0"):
            reached = run(command, model, valid)
            combined = reached.stdout + reached.stderr
            if reached.returncode != 1 or LOAD_FAILED[command] not in combined:
                raise AssertionError(
                    f"{command} did not reach model load with --kv-dtype {valid}:\n{combined}"
                )
            if OPTION_ERROR in combined:
                raise AssertionError(
                    f"{command} refused a valid --kv-dtype {valid}:\n{combined}"
                )
    # A missing catalog model takes serve's check-only path before any
    # download; an invalid value must be refused there too, without touching
    # the network or the model store.
    env = os.environ.copy()
    env["HOME"] = str(pathlib.Path(temporary) / "home")
    env["XDG_DATA_HOME"] = str(pathlib.Path(temporary) / "data")
    env["XDG_CACHE_HOME"] = str(pathlib.Path(temporary) / "cache")
    env["GUFO_MODELS_DIR"] = str(pathlib.Path(temporary) / "models")
    env["GUFO_EXTENSIONS_DIR"] = str(pathlib.Path(temporary) / "extensions")
    missing = subprocess.run(
        [
            binary,
            "serve",
            "llm",
            "--model",
            "qwen4-35b-a3b-q4",
            "--kv-dtype",
            "q4_0",
        ],
        text=True,
        capture_output=True,
        timeout=60,
        env=env,
    )
    combined = missing.stdout + missing.stderr
    if missing.returncode != 2 or OPTION_ERROR not in combined:
        raise AssertionError(
            "serve check-only did not refuse an unknown --kv-dtype before "
            f"download:\n{combined}"
        )
    print("prompt/chat/serve/bench resolve --kv-dtype before model load")
