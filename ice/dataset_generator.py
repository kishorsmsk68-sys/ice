"""Streaming synthetic task dataset generator for Ice.

This deliberately generates records on demand instead of trying to store a
billion/trillion examples. The scenario space is combinatorial and can be
sampled deterministically with a seed, sharded, or streamed into JSONL.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import random
from pathlib import Path
from typing import Iterator


APPS = ("chrome", "notepad", "whatsapp", "gmail", "calendar", "docs", "sheets", "slides")
INTENTS = ("open", "search", "read", "create", "edit", "send", "summarize", "schedule")
FAILURES = ("none", "stale_screen", "wrong_window", "timeout", "permission_denied", "network_error", "low_confidence")
FALLBACKS = ("none", "retry", "fresh_capture", "ocr", "uia", "dom", "keyboard", "replan", "ask_user")
GESTURES = ("none", "move_cursor", "pinch_click", "open_palm_orbit", "open_palm_pause", "two_hand_zoom", "thumbs_up_confirm")


def _text(intent: str, app: str, index: int) -> str:
    samples = {
        "open": f"open {app}",
        "search": f"search {app} for item {index}",
        "read": f"read the latest {app} item",
        "create": f"create a new item in {app}",
        "edit": f"edit item {index} in {app}",
        "send": f"send item {index} using {app}",
        "summarize": f"summarize the latest {app} item",
        "schedule": f"schedule an item in {app}",
    }
    return samples[intent]


def _apps_in_steps(steps: list[str]) -> list[str]:
    """Extract known app labels without mistaking words like 'item' for apps."""
    joined = " ".join(steps).lower()
    return sorted({app for app in APPS if app in joined})


def iter_scenarios(count: int, seed: int = 0, exhaustive: bool = False) -> Iterator[dict]:
    """Yield up to ``count`` reproducible multi-task training scenarios."""
    rng = random.Random(seed)
    base = itertools.product(INTENTS, APPS, FAILURES, FALLBACKS, GESTURES)
    for index in range(count):
        if exhaustive:
            intent, app, failure, fallback, gesture = next(base)
        else:
            intent = rng.choice(INTENTS); app = rng.choice(APPS)
            failure = rng.choice(FAILURES); fallback = rng.choice(FALLBACKS)
            gesture = rng.choice(GESTURES)
        if failure == "none":
            fallback = "none"
        task_count = 1 if rng.random() < 0.55 else rng.randint(2, 5)
        steps = [_text(intent, app, index)]
        for step_no in range(1, task_count):
            steps.append(_text(rng.choice(INTENTS), rng.choice(APPS), index + step_no))
        yield {
            "id": f"ice-synth-{seed}-{index:012d}",
            "input": " then ".join(steps),
            "tasks": steps,
            "apps": _apps_in_steps(steps),
            "failure": failure,
            "fallback_target": fallback,
            "gesture": gesture,
            "labels": {"multi_task": len(steps) > 1, "needs_approval": intent in {"send", "edit", "create"}},
            "expected_behavior": "complete" if failure == "none" else "recover_or_ask_user",
        }


def write_jsonl(path: Path, count: int, seed: int = 0, exhaustive: bool = False) -> None:
    opener = gzip.open if path.suffix == ".gz" else open
    path.parent.mkdir(parents=True, exist_ok=True)
    with opener(path, "wt", encoding="utf-8") as stream:
        for record in iter_scenarios(count, seed, exhaustive):
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream synthetic Ice task scenarios.")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--exhaustive", action="store_true")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.output:
        write_jsonl(args.output, args.count, args.seed, args.exhaustive)
        print(f"wrote {args.count} streamed scenarios to {args.output}")
    else:
        for record in iter_scenarios(args.count, args.seed, args.exhaustive):
            print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
