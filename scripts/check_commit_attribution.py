#!/usr/bin/env python3
"""Refuse a commit message that credits an AI tool (issue #70).

The ``no-ai-attribution`` commit-msg hook in ``.pre-commit-config.yaml`` runs
this on the file git holds the new message in. Exit 0: the message is clean.
Exit 1: a line credits an AI tool, and git makes no commit. Exit 2: the file
could not be read, so nothing was judged.

A line is refused only where it starts with the credit, so a message may still
describe a trailer in a sentence.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

AI_CREDIT_LINES = re.compile(
    r"co-authored-by:.*(copilot|claude|anthropic|openai|chatgpt|cursor|ai[- ]bot)"
    r"|generated (with|by) +([^ ]+ +){0,2}\W?(claude|copilot|chatgpt|openai|gpt|ai\b)"
    r"|\N{ROBOT FACE}.*generated"
    r"|ai[- ]assisted"
    r"|made-with:\s*([^ ]+ +){0,2}cursor"
    r"|agent-logs-url:",
    re.IGNORECASE,
)

# ``git commit -v`` puts the staged diff below this line and drops it from the
# stored message. ``#`` is git's default comment character.
SCISSORS = re.compile(r"# -+ >8 -+$")


def ai_credits(message: str) -> list[str]:
    """The lines of ``message`` that credit an AI tool."""
    credits = []
    for line in message.splitlines():
        if SCISSORS.match(line):
            break
        if AI_CREDIT_LINES.match(line):
            credits.append(line)
    return credits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("message_file", type=Path)
    path = parser.parse_args().message_file
    try:
        message = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        print(f"cannot read the commit message: {error}", file=sys.stderr)
        return 2
    credits = ai_credits(message)
    if not credits:
        return 0
    print("The commit message credits an AI tool; no commit was made:", file=sys.stderr)
    for line in credits:
        # The terminal's encoding may not hold every character of the line.
        encoding = sys.stderr.encoding or "utf-8"
        print("  " + line.encode(encoding, "replace").decode(encoding), file=sys.stderr)
    print("Remove these lines and commit again.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
