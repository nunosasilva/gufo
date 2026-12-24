#!/usr/bin/env python3
"""Concurrent serving measurement for one KV storage of Qwen4-35B-A3B.

Starts `gufo serve`, warms every session, then measures aggregate prefill and
per-user decode for 1..N simultaneous requests. Run it twice, once per
--kv-dtype, and compare the cells.
"""
import argparse
import json
import pathlib
import socket
import subprocess
import sys
import threading
import time
import urllib.request

PROMPT = (
    "Read the following notes and answer the question at the end.\n\n"
    + "\n".join(
        f"Note {i}: the scheduler keeps a queue of text requests, admits them "
        f"while the page budget allows, and charges each session for the state "
        f"it maps. Request {i} walks the cache from the newest frontier."
        for i in range(1, 45)
    )
    + "\n\nQuestion: what does one admitted request cost?"
)


def post(url, body, timeout=1800):
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def health(url, deadline):
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5):
                return True
        except Exception:
            time.sleep(1)
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", default="f16",
                        help="f16, q8_0 or q6_0; always passed to the server, "
                             "so the explicit --kv-dtype f16 path is measured "
                             "too")
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--context", type=int, default=200704)
    parser.add_argument("--port", type=int, default=0,
                        help="0 picks a free port, so a server already "
                             "listening here is never measured")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--gufo", default="gufo",
                        help="the server binary to measure (default: gufo on "
                             "PATH, never a local build directory)")
    parser.add_argument("--out", default=str(
        pathlib.Path.home() / ".cache/gufo-qa/qwen4"))
    parser.add_argument("--concurrency", default="1,2,4,8")
    args = parser.parse_args()

    if args.port == 0:
        args.port = free_port()
    base = f"http://127.0.0.1:{args.port}"
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"serve-{args.dtype}.log"
    log = open(log_path, "w")
    # The name is ours to choose: comparing against the artifact's file name
    # fails for a sharded GGUF, whose served name is the model, not the shard.
    served = "qwen4-kv-concurrency"
    command = [
        args.gufo, "serve", "llm",
        "--model", args.model,
        "--served-model-name", served,
        "--sessions", str(args.sessions),
        "--context", str(args.context),
        "--port", str(args.port),
    ]
    command += ["--kv-dtype", args.dtype]
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 600
        while time.time() < deadline:
            if server.poll() is not None:
                print(f"server exited with {server.returncode}; see {log_path}")
                return 1
            if health(base + "/health", time.time() + 2):
                break
        if server.poll() is not None or not health(base + "/health",
                                                   time.time() + 2):
            print(f"server did not start; see {log_path}")
            return 1
        with urllib.request.urlopen(base + "/v1/models", timeout=30) as response:
            models = json.loads(response.read())["data"]
        model_id = models[0]["id"]
        if model_id != served:
            print(f"server reports {model_id!r}, not {served!r}; refusing to "
                  "measure another server")
            return 1
        print("serving", model_id, "on port", args.port, flush=True)
        # Warm every session so the loaded weights and the state pages of each
        # slot are committed before any measurement.
        for _ in range(args.sessions):
            post(base + "/v1/chat/completions", {
                "model": model_id,
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "temperature": 0,
            })

        rows = []
        for c in [int(v) for v in args.concurrency.split(",")]:
            if c > args.sessions:
                continue
            results = [None] * c

            def worker(i):
                started = time.time()
                try:
                    results[i] = post(base + "/v1/chat/completions", {
                        "model": model_id,
                        "messages": [{"role": "user",
                                      "content": f"Part {i}. " + PROMPT}],
                        "max_tokens": args.tokens,
                        "temperature": 0,
                    })
                except Exception as error:  # noqa: BLE001
                    results[i] = {"error": str(error)}
                results[i]["wall"] = time.time() - started

            threads = [threading.Thread(target=worker, args=(i,))
                       for i in range(c)]
            started = time.time()
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            wall = time.time() - started

            prompt_tokens = 0
            decode_tokens = 0
            prompt_rates = []
            decode_rates = []
            prompts = []
            for result in results:
                if "error" in result:
                    continue
                usage = result.get("usage", {})
                prompt_tokens += usage.get("prompt_tokens", 0)
                decode_tokens += usage.get("completion_tokens", 0)
                timing = result.get("timings") or {}
                if timing.get("prompt_per_second"):
                    prompt_rates.append(timing["prompt_per_second"])
                    prompts.append(timing["prompt_n"])
                if timing.get("predicted_per_second"):
                    decode_rates.append(timing["predicted_per_second"])
            rows.append({
                "concurrency": c,
                "wall_s": round(wall, 2),
                "prompt_tokens": prompt_tokens,
                "decode_tokens": decode_tokens,
                # Per-request rates the server reports for this batch: the
                # decode span of each request, so the mean is the per-user
                # rate and the sum the aggregate one.
                "per_user_decode_tps": round(sum(decode_rates) /
                                             max(len(decode_rates), 1), 1),
                "aggregate_decode_tps": round(sum(decode_rates), 1),
                "per_user_prompt_tps": round(sum(prompt_rates) /
                                             max(len(prompt_rates), 1), 1),
                "aggregate_prompt_tps": round(sum(prompt_rates), 1),
                "wall_prompt_tps": round(prompt_tokens / wall, 1),
            })
            print(json.dumps(rows[-1]), flush=True)
        out = str(out_dir / f"serve-{args.dtype}.json")
        with open(out, "w") as handle:
            json.dump({"dtype": args.dtype, "sessions": args.sessions,
                       "context": args.context, "rows": rows}, handle,
                      indent=2)
        print("wrote", out)
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    sys.exit(main())
