"""Parser for free-text LLM responses."""

from __future__ import annotations

import re

from .model import Decision, VALID_NEXT_ACTIONS


FIELD_NAMES = ("Summary", "Thoughts", "Next Action", "Share", "Attack", "Message", "Memory")
FIELD_RE = re.compile(
    r"(?im)^[ \t]*\*{0,2}(Summary|Thoughts|Next Action|Share|Attack|Message|Memory)"
    r"\*{0,2}[ \t]*:[ \t]*"
)
NEXT_ACTION_RE = re.compile(
    r"(?<![A-Za-z0-9])(y-1|x-1|y\+1|x\+1|stay|reproduce)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
SHARE_RE = re.compile(r"(\d+)\s*-\s*(\d+)")
ATTACK_RE = re.compile(r"(\d+)")


def _extract_fields(text: str) -> dict[str, str]:
    matches = list(FIELD_RE.finditer(text))
    fields: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = match.group(1).lower().replace(" ", "_")
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        fields[name] = text[start:end].strip()
    return fields


def _is_none(value: str) -> bool:
    return value.strip().strip(".").lower() in {"", "none", "null", "n/a"}


def normalize_next_action(value: str) -> str | None:
    match = NEXT_ACTION_RE.search(value or "")
    if match is None:
        return None
    action = match.group(1)
    for valid in VALID_NEXT_ACTIONS:
        if action.lower() == valid:
            return valid
    return None


def parse_response(text: str, max_message_length: int = 250,
                   max_memory_length: int = 1000) -> Decision:
    """Parse a full LLM response into a Decision.

    Missing or malformed optional fields become ``None``/empty. An invalid
    Next Action is left as ``None`` so the engine can re-ask the same prompt.
    """
    fields = _extract_fields(text or "")
    decision = Decision(raw_response=text or "")

    decision.summary = fields.get("summary", "")
    decision.thoughts = fields.get("thoughts", "")

    next_action_raw = fields.get("next_action", "")
    decision.next_action = normalize_next_action(next_action_raw)
    if decision.next_action is None and next_action_raw:
        decision.parse_errors.append(f"invalid next action: {next_action_raw!r}")

    share_raw = fields.get("share", "")
    if not _is_none(share_raw):
        share_match = SHARE_RE.search(share_raw)
        if share_match is not None:
            decision.share_id = int(share_match.group(1))
            decision.share_amount = int(share_match.group(2))
        else:
            decision.parse_errors.append(f"invalid share: {share_raw!r}")

    attack_raw = fields.get("attack", "")
    if not _is_none(attack_raw):
        attack_match = ATTACK_RE.search(attack_raw)
        if attack_match is not None:
            decision.attack_id = int(attack_match.group(1))
        else:
            decision.parse_errors.append(f"invalid attack: {attack_raw!r}")

    message_raw = fields.get("message")
    if message_raw is not None and not _is_none(message_raw):
        decision.message = message_raw[:max_message_length]

    memory_raw = fields.get("memory")
    if memory_raw is not None:
        decision.memory = memory_raw[:max_memory_length]

    return decision
