#!/usr/bin/env python3
r"""What one cold prefill costs the decoders streaming beside it.

Starts nothing: point it at a `gufo serve llm` already running. The whole
measurement depends on the server's prefill cadence, so start it the way the
numbers in `docs/internal/models/qwen4-35b-a3b/BENCHMARKS.md` were taken:

  gufo serve llm --model <shard 1>.gguf --served-model-name qwen4 \
    --sessions 8 --context 200704 --kv-dtype q8_0 --speculative mtp \
    --think off --max-pending-per-client 8 --cache-ram-bytes 2147483648 \
    --port 8080

(The Qwen4 numbers require `--kv-dtype q8_0` from the Qwen4 Q8_0 K/V branch;
this branch's Qwen4 provider has no such option and runs f16, so the numbers
below are the historical protocol reference, not a local reproduction.)

then measure one cell per (decoder count, cold-prefill size):

  python3 tools/bench/prefill_decode_mix.py --base-url http://127.0.0.1:8080 \
    --model qwen4 --decoders 1,4 --prefill 2048,8192 --out mix.json

A cell commits the decode prompt with a one-token request (so the timed streams
are cache hits), streams `--decoders` greedy completions from it, and once the
first has `--start-at` tokens fires a *cold* prefill of a fresh prompt whose
unique head defeats every cached prefix (`prefill_cold` reports the miss).

Calibration is asserted, not assumed, and what the assertion can prove is
stated. The scheduler splits a prompt pass into `ceil(measured pass time /
target decoder wait)` layer groups, but a server that has never prefilled
alone has no measured pass time and takes a target-independent fallback
(`ceil(max_layer_groups * tokens / pass_tokens)`,
`src/runtime/sched/policy.cpp`). A sweep run against such a server measures
the group *cap*, not the target, so every candidate reads the same. The first
cell is therefore a lone 4,096-token prefill with no decoders: it is the
isolated reference *and* the pass the rate estimator samples
(`prefill_chunks`, `active_decode_prefill_chunks == 0`), and the tool refuses
the run unless that pass was cold, unsplit
(`max_prefill_layer_groups == 1`) and long enough to be a sample.

That anchor proves the pass ran alone; it does not prove the cell's group
count came from a measured pass time, because `max_prefill_layer_groups` only
moves when a yield round ran. With `--target-ms` the tool therefore predicts
each cell's group count from the calibration pass and fails a mismatch - but
when the predicted count *equals* the uncalibrated fallback (recorded as
`fallback_layer_groups`; true whenever a full pass needs more target waits
than the profile's cap) that check cannot tell the two apart. Such a cell is
recorded and reported as degenerate instead of being counted as evidence, and
the run prints how many cells were distinguishable.

`lost_ms` is measured against a reference cohort of the *same* size streaming
the same prompt with no prefill at all - a 4-decoder cohort decodes at ~40% of
its solo rate before any prefill interferes, so subtracting a solo stream
would report cohorting as if the prefill had caused it. The tool also proves
the two streams are the same tokens (greedy, compared token by token) before
it subtracts anything, and re-reads the c=1 reference at the end of the run
so in-run drift is visible.

Every window is also reported with the queue time the server charged the
prefill (`prefill_queue_ms`, `usage.gufo.queue_ms`), and the tool warns when a
cell waited for a session: such a cell's wall and `mixed_tps` include that
wait, so they are not a cadence measurement and should not be quoted as one.

`mixed_tps` is the number the trade is decided on: the prefill's prompt tokens
plus every decoder's tokens delivered inside the prefill window, per second of
wall clock. It is the total progress rate of "one prefill beside N decoders",
so a cadence change that buys decode by spending prefill shows up as its net
effect rather than as two numbers to weigh by hand.

`--target-ms`, `--max-groups` and `--group-tokens` are the candidate's three
policy constants. With them the tool predicts the layer-group count the policy
must choose for each cell from the calibration pass's own measured time and
checks it against what the server reports, which catches a candidate whose
constants are not the ones on the command line - subject to the degenerate case
above. They are optional; without them only the "did it split at all"
assertions run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import random
import statistics
import sys
import threading
import time
import urllib.request

# The repo's code prompt, the one `aj1`/`ac1`/`m2` decode cells used, so a
# decode rate here is comparable with theirs (~131-139 tok/s at 8 slots).
DECODE_PROMPT = (
    "Write a single-file Python 3 module that implements a thread-safe LRU "
    "cache with per-entry TTL expiry, a background sweeper thread, and "
    "statistics. Requirements:\n"
    "1. typing generics, dataclasses, and full docstrings on every public "
    "method;\n"
    "2. an internal OrderedDict plus an RLock, with move_to_end on hit and "
    "popitem(last=False) on eviction;\n"
    "3. get, put, delete, clear, stats and a context manager;\n"
    "4. a __main__ block with a twenty-line demonstration.\n"
    "Write the complete file, imports first, no omissions, no commentary "
    "outside the code."
)

# The lone prefill that calibrates the scheduler's pass-time estimate and is
# the cell the interference numbers are read against.
CALIBRATION_TOKENS = 4096

# A yield round only costs the prefill what the decoders actually run, so the
# tool cannot see the candidate's constants. `--target-ms`, `--max-groups` and
# `--group-tokens` let it predict the group count the policy must choose from
# the calibration pass's measured time, and check what the server reports.
POLICY_PASS_TOKENS = 4096

WORDS = (
    "scheduler prompt session queue cache prefix token layer pass budget "
    "window frontier snapshot restore binder allocator stride kernel wave "
    "tile slab arena ledger mark epoch lease table index column row").split()


def body_of(url, payload):
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    return request


def post(url, payload, timeout):
    with urllib.request.urlopen(body_of(url, payload), timeout=timeout) as r:
        return json.loads(r.read()), dict(r.headers)


def get(url, timeout):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.loads(response.read())


def messages(content):
    return [{"role": "user", "content": content}]


def chat_tokens(base, content, timeout):
    """Rendered prompt length of a chat request, template included."""
    payload, _ = post(base + "/v1/chat/completions/input_tokens",
                      {"messages": messages(content)}, timeout)
    return int(payload["input_tokens"])


def cold_prompt(base, tag, tokens, timeout):
    """A chat prompt of exactly `tokens` rendered tokens, no cached prefix."""
    rng = random.Random(tag)
    # Unique head: no cached prefix can match, so the prefill is cold.
    parts = [f"Cell {tag}: the notes below are a measurement, not a task.\n\n"]
    count = chat_tokens(base, "".join(parts), timeout)
    for _ in range(96):
        if count == tokens:
            break
        # A word here is ~1.3 tokens, so reach the target in a few steps and
        # then walk the last few tokens one word at a time.
        missing = tokens - count
        step = (max(1, int(missing / 1.3)) if missing > 3 else 1)
        sentence = " ".join(rng.choice(WORDS) for _ in range(step))
        candidate = "".join(parts) + f"{sentence}. "
        trial = chat_tokens(base, candidate, timeout)
        if trial <= tokens and trial > count:
            parts.append(f"{sentence}. ")
            count = trial
        elif missing > 0:
            parts.append(rng.choice(WORDS) + " ")
            count = chat_tokens(base, "".join(parts), timeout)
            if count > tokens:
                parts[-1] = ""
                count = chat_tokens(base, "".join(parts), timeout)
                break
        else:
            break
    text = "".join(parts)
    return text, chat_tokens(base, text, timeout)


def stream(base, model, prompt, tokens, timeout, on_token=None):
    """POST /v1/completions streamed, keeping one arrival time per token."""
    payload = {"model": model, "prompt": prompt, "max_tokens": tokens,
               "temperature": 0, "ignore_eos": True, "stream": True,
               "stream_options": {"include_usage": True}}
    request = urllib.request.Request(
        base + "/v1/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "Accept": "text/event-stream"})
    times, texts, usage, failure = [], [], None, None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                now = time.monotonic()
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("prompt_progress") is not None:
                    continue
                usage = chunk.get("usage") or usage
                text = "".join(choice.get("text") or ""
                               for choice in chunk.get("choices") or [])
                if text:
                    times.append(now)
                    texts.append(text)
                    if on_token is not None:
                        on_token(len(times))
    except Exception as error:  # noqa: BLE001 - reported, never masked
        failure = f"{type(error).__name__}: {error}"
    return {"times": times, "texts": texts, "usage": usage,
            "error": failure}


def reference(base, model, decoders, args):
    """`decoders` streams from the cached prompt with nothing else running."""
    post(base + "/v1/completions",
         {"model": model, "prompt": DECODE_PROMPT, "max_tokens": 1,
          "temperature": 0}, args.timeout)
    results = [None] * decoders
    threads = [threading.Thread(
        target=lambda i: results.__setitem__(
            i, stream(base, model, DECODE_PROMPT, args.tokens, args.timeout)),
        args=(index,), daemon=True) for index in range(decoders)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(args.timeout)
    rows = []
    for index, result in enumerate(results):
        if result is None or result["error"] or not result["times"]:
            raise SystemExit(f"reference c={decoders} decoder {index} failed: "
                             + ((result or {}).get("error") or "no token"))
        first = result["times"][0]
        offsets = [round(value - first, 6) for value in result["times"]]
        rows.append({"decoder": index,
                     "offsets_s": offsets,
                     "text": "".join(result["texts"]),
                     "cached_tokens": (result["usage"] or {})
                     .get("cached_tokens")})
    joined = [row["text"] for row in rows]
    if any(text != joined[0] for text in joined):
        raise SystemExit(f"reference c={decoders}: the cohort's streams "
                         "diverged from each other")
    if rows[0]["cached_tokens"] in (0, None):
        raise SystemExit(f"reference c={decoders}: the decode prompt was not "
                         f"cached (cached_tokens={rows[0]['cached_tokens']})")
    gaps = [1000 * (b - a) for a, b in zip(rows[0]["offsets_s"],
                                           rows[0]["offsets_s"][1:])]
    per_user = (len(rows[0]["offsets_s"]) - 1) / rows[0]["offsets_s"][-1]
    return {"decoders": decoders, "per_user_tps": round(per_user, 2),
            "aggregate_tps": round(per_user * decoders, 2),
            "longest_gap_ms": round(max(gaps), 1),
            "tokens": len(rows[0]["offsets_s"]),
            "text_sha256": hashlib.sha256(joined[0].encode()).hexdigest(),
            "rows": rows}


def prefill_request(base, model, prompt, args):
    """One cold prompt through the route that reports the yield counters."""
    payload = {"model": model, "messages": messages(prompt), "max_tokens": 1,
               "temperature": 0}
    started = time.monotonic()
    try:
        response, headers = post(base + "/v1/chat/completions", payload,
                                 args.timeout)
        failure = None
    except Exception as error:  # noqa: BLE001 - a failed cell, not a crash
        response, headers = None, {}
        failure = f"{type(error).__name__}: {error}"
    done = time.monotonic()
    return response, headers, started, done, failure


def decoder_row(index, result, window, reference_row, prompt_tokens):
    """One stream's rates, gaps and loss around the prefill window."""
    times, texts = result["times"], result["texts"]
    fired, done = window
    offsets = reference_row["offsets_s"]
    gaps = [1000 * (b - a) for a, b in zip(times, times[1:])]
    before = [i for i, at in enumerate(times) if at < fired]
    during = [i for i, at in enumerate(times) if fired <= at <= done]
    after = [i for i, at in enumerate(times) if at > done]
    inside = [gaps[i] for i in range(len(gaps))
              if times[i + 1] > fired and times[i] < done]
    want = reference_row["text"]
    got = "".join(texts)
    matched = 0
    while (matched < len(got) and matched < len(want)
           and got[matched] == want[matched]):
        matched += 1

    def tps(first, last):
        if last > first and times[last] > times[first]:
            return round((last - first) / (times[last] - times[first]), 2)
        return None

    lost = None
    if before and after and len(offsets) > after[0]:
        tail, head = before[-1], after[0]
        # Same token stream (asserted by the caller), and the same cohort:
        # the reference is this decoder count's own no-prefill cohort.
        lost = round(1000 * ((times[head] - times[tail])
                             - (offsets[head] - offsets[tail])), 1)
    return {
        "decoder": index, "error": result["error"], "tokens": len(times),
        "cached_tokens": (result["usage"] or {}).get("cached_tokens"),
        "text_matches_reference": got == want,
        "text_bytes_matched": matched,
        "before_tps": tps(0, before[-1]) if before else None,
        "during_tps": (round(len(during) / (done - fired), 2)
                       if during and done > fired else None),
        "after_tps": tps(after[0], len(times) - 1) if after else None,
        "tokens_before": len(before), "tokens_during": len(during),
        "tokens_after": len(after), "lost_ms": lost,
        "lost_ms_per_1k_prompt": round(1000.0 * lost / prompt_tokens)
        if lost is not None and prompt_tokens else None,
        "longest_gap_ms": round(max(gaps), 1) if gaps else None,
        "longest_window_gap_ms": round(max(inside), 1) if inside else None,
    }


def aggregate(rows, decoders):
    """Per-cell medians and totals over its decoders."""
    good = [row for row in rows if not row["error"]]
    keys = ("before_tps", "during_tps", "after_tps", "longest_gap_ms",
            "longest_window_gap_ms", "lost_ms", "lost_ms_per_1k_prompt")
    values = {key: [row[key] for row in good if row[key] is not None]
              for key in keys}
    during = [row["during_tps"] for row in good if row["during_tps"]]
    return {"decoders": decoders, "ok": len(good),
            "aggregate_during_tps": round(sum(during), 2) if during else None,
            # Worst decoder, not the median: the median hides the one that
            # lost 20x more and the owner's complaint is about the worst one.
            "max_lost_ms": max(values["lost_ms"], default=None),
            **{key: (round(statistics.median(items), 2) if items else None)
               for key, items in values.items()}}


def predicted_groups(args, anchor_ms, prompt_tokens):
    """The group count the policy must choose for this cell's chunk.

    `policy.cpp` asks `ceil(estimated pass time / target decoder wait)`,
    clamped to the profile's cap and to one group per `group_tokens` of the
    chunk, from the pass time the calibration cell measured. Zero means the
    caller did not pass the candidate's constants, so nothing is predicted.
    """
    if not args.target_ms or not anchor_ms:
        return None
    chunk = min(prompt_tokens, POLICY_PASS_TOKENS)
    estimate = anchor_ms * chunk / CALIBRATION_TOKENS
    groups = math.ceil(estimate / args.target_ms)
    ceiling = min(args.max_groups or groups,
                  math.ceil(chunk / (args.group_tokens or 512)))
    return max(1, min(groups, ceiling))


def fallback_groups(args, prompt_tokens):
    """The group count an uncalibrated server takes for this cell's chunk.

    `policy.cpp` falls back to `ceil(max_layer_groups * tokens / pass_tokens)`
    and clamps that to the profile's cap and to one group per `group_tokens`.
    When it equals the predicted count the group check cannot tell a
    calibrated server from an uncalibrated one, and the cell says so.
    """
    if not args.max_groups:
        return None
    chunk = min(prompt_tokens, POLICY_PASS_TOKENS)
    groups = math.ceil(args.max_groups * chunk / POLICY_PASS_TOKENS)
    ceiling = min(args.max_groups,
                  math.ceil(chunk / (args.group_tokens or 512)))
    return max(1, min(groups, ceiling))


def run_cell(base, model, decoders, size, args, reference_doc, anchor_ms=None):
    """One (decoder count, cold-prefill size) cell."""
    tag = f"{args.tag}-d{decoders}-p{size}-{int(time.time() * 1e3) % 100000}"
    prompt, _ = cold_prompt(base, tag, size, args.timeout)
    # Commit the decode prompt: the timed streams must be cache hits, or
    # "decode before" is a prefill.
    post(base + "/v1/completions",
         {"model": model, "prompt": DECODE_PROMPT, "max_tokens": 1,
          "temperature": 0}, args.timeout)
    armed, results = threading.Event(), [None] * decoders

    def decoder(index):
        def on_token(count):
            if index == 0 and count >= args.start_at:
                armed.set()
        results[index] = stream(base, model, DECODE_PROMPT, args.tokens,
                                args.timeout, on_token)

    threads = [threading.Thread(target=decoder, args=(i,), daemon=True)
               for i in range(decoders)]
    for thread in threads:
        thread.start()
    failures = []
    # No decoder: the prefill runs alone, which is also what teaches the
    # scheduler's prefill rate the cost of a pass.
    if threads and not armed.wait(args.timeout):
        for thread in threads:
            thread.join(1)
        raise SystemExit(f"decoder 0 never reached {args.start_at} tokens")
    response, headers, fired, done, failure = prefill_request(
        base, model, prompt, args)
    for thread in threads:
        thread.join(args.timeout)
    if failure:
        raise SystemExit(f"prefill request failed: {failure}")
    usage = response.get("usage") or {}
    gufo = usage.get("gufo") or {}
    called = int(usage.get("prompt_tokens") or 0)
    cached = usage.get("cached_tokens", (usage.get("prompt_tokens_details")
                                         or {}).get("cached_tokens"))
    prefill_ms = gufo.get("prefill_ms")
    queue_ms = gufo.get("queue_ms")
    chunks = gufo.get("prefill_chunks")
    cold = cached == 0
    groups = gufo.get("max_prefill_layer_groups")
    yields = gufo.get("prefill_yield_rounds")
    window = done - fired
    notes = []
    rows = []
    for index, result in enumerate(results):
        if result is None:
            failures.append(f"decoder {index} never returned")
            continue
        rows.append(decoder_row(index, result, (fired, done),
                                reference_doc["rows"][index], called))
    if not cold:
        failures.append(f"the prefill was not cold (cached_tokens={cached})")
    if not prefill_ms:
        failures.append("the server reported no prefill_ms")
    if decoders == 0:
        # The calibration pass: it must have run alone and unsplit, as one rate
        # sample. `max_prefill_layer_groups` only moves when a yield round ran,
        # so it proves the pass was not split, not that the rate estimator took
        # it: `prefill_chunks` and the absence of steps beside decoders do.
        if groups != 1:
            failures.append(
                f"the calibration pass was not unsplit (max_prefill_layer_"
                f"groups={groups}); the server's rate estimate is not the "
                "one this run measures")
        if not chunks:
            failures.append("the calibration pass was not a rate sample "
                            "(the server reported no prefill_chunks)")
        if called < 256:
            failures.append(f"the calibration pass was {called} tokens; the "
                            "rate estimator ignores fewer than 256")
    else:
        if groups is None or groups <= 1:
            failures.append(
                f"the server did not split the pass (max_prefill_layer_"
                f"groups={groups}); an uncalibrated server splits every pass "
                "into its cap and this run would measure nothing")
        if not yields:
            failures.append("no yield round ran during the pass")
        expected = predicted_groups(args, anchor_ms, called)
        if expected is not None and groups != expected:
            failures.append(
                f"the pass split into {groups} groups, the policy's own "
                f"arithmetic over the calibration pass ({anchor_ms:.0f} ms) "
                f"predicts {expected}; the measured x-axis is not the "
                "candidate's target")
        if expected is not None and expected == fallback_groups(args, called):
            notes.append(
                f"calibration check degenerate: the predicted {expected} "
                "groups equal the uncalibrated fallback, so this cell cannot "
                "tell a calibrated server from an uncalibrated one")
    for row in rows:
        if row["error"]:
            failures.append(f"decoder {row['decoder']}: {row['error']}")
        elif row["cached_tokens"] in (0, None):
            failures.append(f"decoder {row['decoder']} missed its prompt "
                            f"(cached_tokens={row['cached_tokens']})")
        elif decoders and not row["text_matches_reference"]:
            failures.append(
                f"decoder {row['decoder']} token stream diverged from the "
                f"reference after {row['text_bytes_matched']} bytes; no "
                "lost_ms is reported")
        elif row["tokens_after"] < 200:
            print(f"warning: cell d{decoders} p{size} decoder "
                  f"{row['decoder']} has only {row['tokens_after']} tokens "
                  "after the window", file=sys.stderr)
    if queue_ms is not None and queue_ms > 50:
        notes.append(
            f"the prefill waited {queue_ms:.0f} ms for a session; its wall "
            "and mixed_tps include that wait and are not a cadence "
            "measurement")
        print(f"warning: d{decoders} p{size}: the prefill waited "
              f"{queue_ms:.0f} ms for a session", file=sys.stderr)
    if failures:
        for row in rows:
            row["lost_ms"] = None
            row["lost_ms_per_1k_prompt"] = None
    summary = aggregate(rows, decoders)
    delivered = sum(row["tokens_during"] for row in rows if not row["error"])
    return {
        "tag": tag, "decoders": decoders, "requested_prefill_tokens": size,
        "prefill_prompt_tokens": called, "prefill_cached_tokens": cached,
        "prefill_cold": cold,
        "prefill_ms": prefill_ms,
        "prefill_queue_ms": queue_ms,
        "prefill_chunks": chunks,
        "prefill_tps": round(called / (prefill_ms / 1000), 2)
        if prefill_ms else None,
        "prefill_server_tps": usage.get("prompt_tokens_per_second"),
        "prefill_wall_ms": round(1000 * window, 1),
        "prefill_wall_tps": round(called / window, 1) if window > 0 else None,
        "prefill_ttft_ms": header_ms(headers.get("Server-Timing"), "ttft"),
        "max_prefill_layer_groups": groups,
        "expected_layer_groups": predicted_groups(args, anchor_ms, called),
        "fallback_layer_groups": fallback_groups(args, called),
        "prefill_yield_rounds": yields,
        # The number that decides whether interleaving is worth anything:
        # prompt tokens plus every decoder's tokens, per second of wall.
        "mixed_tps": round((called + delivered) / window, 1)
        if window > 0 else None,
        "decode": rows, "aggregate": summary, "failures": failures,
        "notes": notes,
    }


def header_ms(header, name):
    """One `name;dur=<ms>` value of a Server-Timing header."""
    found = [item for item in (header or "").split(",")
             if item.strip().startswith(name + ";dur=")]
    return float(found[0].strip().split("=")[1]) if found else None


def print_cell(cell):
    summary = cell["aggregate"]
    print(json.dumps({
        "decoders": cell["decoders"],
        "prefill": cell["prefill_prompt_tokens"],
        "cold": cell["prefill_cold"],
        "groups": cell["max_prefill_layer_groups"],
        "expected_groups": cell["expected_layer_groups"],
        "fallback_groups": cell["fallback_layer_groups"],
        "yields": cell["prefill_yield_rounds"],
        "ttft_ms": cell["prefill_ttft_ms"],
        "queue_ms": cell.get("prefill_queue_ms"),
        "prefill_wall_tps": cell["prefill_wall_tps"],
        "prefill_tps": cell["prefill_tps"],
        "before_tps": summary.get("before_tps"),
        "during_tps": summary.get("during_tps"),
        "after_tps": summary.get("after_tps"),
        "aggregate_during_tps": summary.get("aggregate_during_tps"),
        "mixed_tps": cell["mixed_tps"],
        "longest_gap_ms": summary.get("longest_window_gap_ms"),
        "lost_ms": summary.get("lost_ms"),
        "max_lost_ms": summary.get("max_lost_ms"),
        "notes": cell.get("notes"),
        "failures": cell["failures"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080",
                        help="a running `gufo serve llm`")
    parser.add_argument("--model", default="",
                        help="served model name (empty: the only one)")
    parser.add_argument("--decoders", default="1",
                        help="decode streams per cell, comma separated")
    parser.add_argument("--prefill", default="2048",
                        help="cold prefill sizes in prompt tokens")
    parser.add_argument("--tokens", type=int, default=1024,
                        help="tokens each decoder streams")
    parser.add_argument("--start-at", type=int, default=96,
                        help="arm on decoder 0's token count")
    parser.add_argument("--tag", default="mix",
                        help="cell tag; makes every prefill prompt unique")
    parser.add_argument("--timeout", type=float, default=1800,
                        help="per-request timeout in seconds")
    parser.add_argument("--target-ms", type=float, default=0.0,
                        help="the candidate's kTargetDecoderWait, for the "
                        "group-count check (0: do not check)")
    parser.add_argument("--max-groups", type=int, default=0,
                        help="the candidate's max layer groups")
    parser.add_argument("--group-tokens", type=int, default=0,
                        help="the candidate's fewest tokens per group")
    parser.add_argument("--settle", type=float, default=3.0,
                        help="seconds to let snapshots and disk writes settle "
                        "before the calibration pass")
    parser.add_argument("--out", default="",
                        help="JSON output path; written after every cell")
    args = parser.parse_args()
    if args.tokens <= args.start_at + 64:
        raise SystemExit("--tokens must exceed --start-at by a window")
    decoders = [int(value) for value in args.decoders.split(",") if value]
    sizes = [int(value) for value in args.prefill.split(",") if value]
    base = args.base_url.rstrip("/")
    served = [entry["id"] for entry in
              get(base + "/v1/models", 60)["data"]]
    if args.model and args.model not in served:
        raise SystemExit(f"server serves {served}, not {args.model!r}")
    model = args.model or served[0]
    document = {"tool": "prefill_decode_mix", "args": vars(args),
                "server": server_identity(base, args.timeout),
                "model": model, "decode_prompt_tokens": chat_tokens(
                    base, DECODE_PROMPT, args.timeout),
                "references": {}, "cells": [], "solo_drift": None,
                "failures": []}
    path = pathlib.Path(args.out) if args.out else None

    def write():
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(document, indent=1) + "\n")

    # One reference cohort per decoder count, with no prefill at all.
    for count in sorted({1, *decoders}):
        document["references"][str(count)] = reference(base, model, count,
                                                       args)
        doc = document["references"][str(count)]
        print(f"reference c={count}: {doc['per_user_tps']} tok/s/user, "
              f"{doc['aggregate_tps']} aggregate, longest gap "
              f"{doc['longest_gap_ms']} ms", flush=True)
    write()
    # A capture still running when the calibration pass starts would make it
    # a peer-waiting pass, whose time the rate estimator refuses to record.
    time.sleep(args.settle)
    # The lone 4,096-token prefill: isolated reference *and* calibration.
    anchor = run_cell(base, model, 0, CALIBRATION_TOKENS, args,
                      {"rows": []})
    document["cells"].append(anchor)
    document["failures"] += [f"calibration: {item}"
                             for item in anchor["failures"]]
    print("calibration pass:", end=" ")
    print_cell(anchor)
    write()
    if anchor["failures"]:
        print("aborting: the server's prefill rate is not calibrated",
              file=sys.stderr)
        return 1
    for count in decoders:
        for size in sizes:
            cell = run_cell(base, model, count, size, args,
                            document["references"][str(count)],
                            anchor["prefill_ms"])
            document["cells"].append(cell)
            document["failures"] += [
                f"d{count} p{size}: {item}" for item in cell["failures"]]
            print_cell(cell)
            write()
    # Re-read the solo reference: a drift between the two bounds every
    # lost_ms in the run, so it is reported, not assumed away.
    end = reference(base, model, 1, args)
    start = document["references"]["1"]["rows"][0]["offsets_s"]
    end_offsets = end["rows"][0]["offsets_s"]
    span = min(len(start), len(end_offsets))
    drift = 1000 * ((end_offsets[span - 1] - end_offsets[0])
                    - (start[span - 1] - start[0]))
    document["solo_drift"] = {
        "start_s": start[span - 1], "end_s": end_offsets[span - 1],
        "delta_ms": round(drift, 1),
        "percent": round(100 * drift / (1000 * start[span - 1]), 2)}
    write()
    if document["failures"]:
        print(f"FAILED: {len(document['failures'])} cell checks failed",
              file=sys.stderr)
        for item in document["failures"]:
            print("  " + item, file=sys.stderr)
        return 1
    # The group check only distinguishes a calibrated server from the
    # uncalibrated fallback where the two disagree, which they need not.
    measured = [cell for cell in document["cells"] if cell["decoders"]]
    degenerate = [cell for cell in measured
                  if cell["expected_layer_groups"] is not None
                  and cell["expected_layer_groups"]
                  == cell["fallback_layer_groups"]]
    document["calibration_checks"] = {
        "cells": len(measured), "degenerate": len(degenerate)}
    write()
    if degenerate:
        print(f"group check: {len(measured) - len(degenerate)} of "
              f"{len(measured)} cells distinguish a calibrated server from "
              f"the uncalibrated fallback; {len(degenerate)} are degenerate "
              "at these constants (predicted == fallback)", flush=True)
    print("all cell checks passed", flush=True)
    return 0


def server_identity(base, timeout):
    """What the numbers were taken on: a mix JSON must be tie-able to it."""
    identity = {}
    try:
        props = get(base + "/props", timeout)
        for key in ("build_info", "total_slots", "max_prompt_tokens",
                    "model_path"):
            if key in props:
                identity[key] = props[key]
    except Exception as error:  # noqa: BLE001 - informational only
        identity["error"] = str(error)
    return identity


if __name__ == "__main__":
    sys.exit(main())
