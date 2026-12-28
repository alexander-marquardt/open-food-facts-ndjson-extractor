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

# The tools and credit shapes are those of ``scripts/check_commit_msg.py`` in
# alexander-marquardt/synthetic-ecommerce-data. That script also refuses a tool
# named anywhere in the message; this one judges only how a line starts.
# Word boundaries keep people out: "Hallman" holds "llm", and Devin is a first
# name, so only the ``devin-ai`` account is matched.
AI_TOOL = (
    r"(?:\bclaude(?![a-z])|anthropic|copilot|openai|gpt|\bcursor\b|\bllms?\b"
    r"|\bai[- ]bot\b|\bdevin-ai|\b(?:aider|codex|windsurf|gemini)\b"
    r"|\b(?:opus|sonnet|haiku|o\d-(?:mini|preview))\b|(?<![/\w.])assistant\b)"
)

AI_CREDIT_LINES = re.compile(
    # A list marker or a quote mark may come before the credit.
    r"[\s>*-]*(?:"
    # A trailer: Co-authored-by, Reviewed-by, Generated-by and the like.
    rf"(?:co-?authored[- ]?by\b|[\w-]+-by\s*:).*(?:{AI_TOOL}|\[bot\])"
    # The generator repo refuses this trailer whatever name it carries.
    r"|assisted[- ]by\s*:"
    r"|(?:generat(?:ed|ing)|written|drafted|authored|created|made)"
    # A bare "ai" counts in a phrase, but not as the domain of an address.
    rf"[- ](?:with|by|using)\b.{{0,40}}?(?:{AI_TOOL}|(?<![/\w.@])(?:ai|bot)\b)"
    r"|ai[- ](?:assisted|generated|written|authored|drafted)\b"
    r"|\N{ROBOT FACE}"
    r"|(?:agent-logs-url|claude-session)\s*:"
    r"|potential fix for pull request finding"
    r")",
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
