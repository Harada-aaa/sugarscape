"""Parser for free-text LLM responses.

The prompt asks for labeled lines such as ``Next Action: y+1``, but models
often decorate those labels (Markdown bold, bullets, parenthetical reminders
copied from the prompt).  The regexes below therefore accept both the plain
form and the common decorated forms while keeping the section boundaries
line-based.
"""

from __future__ import annotations

import re

from .model import Decision, VALID_NEXT_ACTIONS


FIELD_NAMES = ("Summary", "Thoughts", "Next Action", "Share", "Attack", "Message", "Memory")

# A field label may be preceded by list/table decorations, wrapped in Markdown
# emphasis, and followed by an annotation copied from the prompt, for example:
#   **Next Action (choose only one; y-1|x-1|...):** y+1
#   | Share: | none |
_FIELD_ALTERNATION = r"(?:Next\s+Action|Summary|Thoughts|Share|Attack|Message|Memory)"
FIELD_RE = re.compile(
    r"(?im)^[ \t]*"
    r"(?:(?:[|>#*_`~-]+|\d+[.)])[ \t]*)*"
    rf"(?P<label>{_FIELD_ALTERNATION})"
    r"[ \t*_`~]*"
    r"(?:[ \t]*[\(\[][^)\]\n]*[\)\]])?"
    r"[ \t*_`~]*"
    r"[:：]"
    r"[ \t*_`~]*"
)
NEXT_ACTION_RE = re.compile(
    r"(?<![A-Za-z0-9])(y-1|x-1|y\+1|x\+1|stay|reproduce)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
# Explicit choices like "I choose x+1", "selected: north (y-1)", or
# "action is stay" are more reliable than the first token in the field.
ACTION_HINT_RE = re.compile(
    r"(?i)\b(?:next\s+action|action|move|choose|chosen|select|selected|go)\b"
    r"[^A-Za-z0-9]{0,30}"
    r"(y-1|x-1|y\+1|x\+1|stay|reproduce)\b"
)
SHARE_RE = re.compile(r"(?:Agent\s*)?(\d+)\s*[-–—]\s*(\d+)", re.IGNORECASE)
ATTACK_RE = re.compile(r"(?:Agent\s*)?(\d+)", re.IGNORECASE)
_LEADING_DECORATION_RE = re.compile(r"^[\s*_`~#>|]+")
_TRAILING_DECORATION_RE = re.compile(r"[\s*_`~|]+$")
_NONE_RE = re.compile(
    r"(?i)^(?:none|null|n/?a|nothing|not\s+applicable|optional|"
    r"not\s+(?:necessary|needed)|no\b)"
)
_NONE_EXACT_RE = re.compile(
    r"(?i)^(?:none|null|n/?a|nothing|not\s+applicable|optional|"
    r"not\s+(?:necessary|needed)|no)$"
)
_ECHO_HINT_RE = re.compile(r"(?i)<id>|<amount>|optional|adjacent agent|energy to share")
_WRAPPING_PUNCTUATION = " .,;:()[]{}"


def _extract_fields(text: str) -> dict[str, str]:
    matches = list(FIELD_RE.finditer(text))
    fields: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = match.group("label").lower().replace(" ", "_")
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        fields[name] = text[start:end].strip()
    return fields


def _clean_value(value: str) -> str:
    """Strip Markdown/table decorations that commonly surround short values."""
    cleaned = (value or "").replace("：", ":").strip()
    cleaned = _LEADING_DECORATION_RE.sub("", cleaned)
    cleaned = _TRAILING_DECORATION_RE.sub("", cleaned)
    return cleaned.strip().strip("\"'“”‘’").strip()


def _value_after_echo(value: str) -> str:
    """Keep the actual value from an accidentally repeated instruction line.

    Models sometimes copy a prompt line verbatim, e.g.
    ``Share: <id>-<amount> (optional ...): none``.  In that case the value the
    model intended is after the final colon.
    """
    if ":" in value:
        head, tail = value.rsplit(":", 1)
        if _ECHO_HINT_RE.search(head):
            return tail.strip()
    return value


def _is_none(value: str, allow_explanation: bool = True) -> bool:
    cleaned = _clean_value(value).strip(_WRAPPING_PUNCTUATION)
    if not cleaned:
        return True
    if _NONE_EXACT_RE.match(cleaned):
        return True
    if not allow_explanation:
        return False
    # A model may copy the format placeholder (``<id>-<amount>``) without
    # supplying an actual value.
    if re.match(r"(?i)^<\s*(?:id|amount)\s*>", cleaned):
        return True
    return bool(_NONE_RE.match(cleaned))


def _canonical_action(value: str) -> str | None:
    lowered = value.lower()
    for valid in VALID_NEXT_ACTIONS:
        if lowered == valid:
            return valid
    return None


def normalize_next_action(value: str) -> str | None:
    cleaned = _clean_value(value)
    if not cleaned:
        return None

    direct = _canonical_action(cleaned)
    if direct is not None:
        return direct

    hint = ACTION_HINT_RE.search(cleaned)
    if hint is not None:
        return _canonical_action(hint.group(1))

    # If the response echoes a choice list and then appends the actual choice
    # (``...|stay|reproduce: x-1``), prefer the value after the last separator.
    tail = re.split(r"(?:->|=>|:)", cleaned)[-1]
    tokens = NEXT_ACTION_RE.findall(tail)
    if tokens:
        return _canonical_action(tokens[0])

    tokens = NEXT_ACTION_RE.findall(cleaned)
    if tokens:
        return _canonical_action(tokens[0])
    return None


def parse_response(text: str, max_message_length: int = 250,
                   max_memory_length: int = 1000) -> Decision:
    """Parse a full LLM response into a Decision.

    Missing or malformed optional fields become ``None``/empty. An invalid
    Next Action is left as ``None`` so the engine can re-ask the same prompt.
    """
    fields = _extract_fields(text or "")
    decision = Decision(raw_response=text or "")

    decision.summary = _clean_value(fields.get("summary", ""))
    decision.thoughts = _clean_value(fields.get("thoughts", ""))

    next_action_raw = fields.get("next_action", "")
    decision.next_action = normalize_next_action(next_action_raw)
    if decision.next_action is None and next_action_raw:
        decision.parse_errors.append(f"invalid next action: {next_action_raw!r}")

    share_raw = _value_after_echo(fields.get("share", ""))
    if not _is_none(share_raw):
        share_match = SHARE_RE.search(_clean_value(share_raw))
        if share_match is not None:
            decision.share_id = int(share_match.group(1))
            decision.share_amount = int(share_match.group(2))
        else:
            decision.parse_errors.append(f"invalid share: {share_raw!r}")

    attack_raw = _value_after_echo(fields.get("attack", ""))
    if not _is_none(attack_raw):
        attack_match = ATTACK_RE.search(_clean_value(attack_raw))
        if attack_match is not None:
            decision.attack_id = int(attack_match.group(1))
        else:
            decision.parse_errors.append(f"invalid attack: {attack_raw!r}")

    message_raw = fields.get("message")
    if message_raw is not None and not _is_none(message_raw, allow_explanation=False):
        decision.message = message_raw[:max_message_length]

    memory_raw = fields.get("memory")
    if memory_raw is not None:
        decision.memory = memory_raw[:max_memory_length]

    return decision
