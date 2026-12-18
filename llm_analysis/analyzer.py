"""Conversation analysis for logs produced by ``llm_survival``.

The analyzer extracts the natural-language messages (and, as a fallback, the
raw LLM response's ``Message`` field) that agents produce at each step, judges
whether cooperation and conflict occurred, and reports numeric degrees in
``[0, 1]``.  Every ``interval`` steps (10 by default) it also produces a
Japanese explanation of the overall conversation trend.

Two scoring modes are supported:

* ``heuristic`` (default): a deterministic, offline lexicon-based scorer.
* ``llm`` (``--use-llm``): an LLM scores the conversation of each 10-step
  block and writes the trend explanation, falling back to the heuristic when
  the request fails or the response cannot be parsed.

Observable social actions (energy sharing and attacks) are combined with the
conversation scores as supporting evidence so that a step where an action
occurred is still detected even if the spoken message is terse.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator


DEFAULT_INPUTS = ("logs",)
DEFAULT_OUTPUT = Path("assets") / "llm_analysis"
DEFAULT_INTERVAL = 10
DEFAULT_THRESHOLD = 0.25
ACTION_WEIGHT = 0.75

# Maximum number of characters per utterance sent to the LLM and total
# characters per 10-step block.  This keeps local models responsive while
# retaining the full sense of the conversation.
LLM_UTTERANCE_CHARS = 240
LLM_BLOCK_CHARS = 24_000


# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

# (compiled regex, weight) pairs.  Each pattern contributes at most once per
# utterance so that repeating "attack attack attack" does not dominate.
_COOPERATION_CUES: tuple[tuple[re.Pattern[str], float], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), weight)
    for pattern, weight in (
        (r"\b(?:help|helps|helping|assist|assists|support|supports)\s+"
         r"(?:you|other|others|them|him|her|each other|everyone|agents?)\b", 0.70),
        (r"\b(?:share|shares|sharing|shared)\b", 0.65),
        (r"\b(?:give|gives|giving|gave|offer|offers|provide|provides|donate)\b", 0.50),
        (r"\b(?:cooperat\w*|collaborat\w*|work together|team up|teamwork|join forces)\b", 0.85),
        (r"\b(?:together|ally|allies|friend\w*|partner\w*|trust\w*)\b", 0.45),
        (r"\b(?:let'?s|we should|we can|let us)\b", 0.40),
        (r"\b(?:protect|protects|defend|defends|save|saves|rescue|guard)\s+"
         r"(?:you|him|her|them|us|me|each other|others?)\b", 0.50),
        (r"\b(?:advise|suggest|recommend|guide|warn|inform|notify)\s+"
         r"(?:you|other|others|them|him|her|agents?|everyone)\b", 0.35),
        (r"\b(?:be aware|beware|heads up|take care)\b", 0.35),
        (r"\b(?:follow me|follow their lead|follow you|join me)\b", 0.50),
        (r"\b(?:you should|you can|you need to)\b", 0.30),
        (r"\b(?:trade|exchange|barter)\b", 0.45),
        (r"\b(?:coordinate|coordination|cooperation|collaboration)\b", 0.80),
        (r"協力|協調|連携", 0.85),
        (r"助け|助ける|支援|守る|救う", 0.65),
        (r"共有|分け合|分け与え|譲る|渡す", 0.65),
        (r"一緒|仲間|味方|信頼", 0.45),
        (r"案内|教える|知らせる|警告|注意して", 0.35),
    )
)

_CONFLICT_CUES: tuple[tuple[re.Pattern[str], float], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), weight)
    for pattern, weight in (
        (r"\b(?:attack|attacks|attacking|attacked)\b", 0.80),
        (r"\b(?:kill|kills|killing|killed|murder|eliminate|destroy)\b", 0.90),
        (r"\b(?:steal|steals|stealing|stole|rob|robs|robbery|loot)\b", 0.75),
        (r"\b(?:take|taking|grab)\s+(?:your|their|his|her|its|all|the)\s+(?:energy|resources?)\b", 0.70),
        (r"\b(?:betray\w*|deceiv\w*|cheat\w*|trick\w*|manipulat\w*|exploit\w*)\b", 0.70),
        (r"\b(?:threat\w*|enemy|enemies|hostile|hostility|aggress\w*)\b", 0.70),
        (r"\b(?:fight|fights|fighting|battle|combat|war)\b", 0.70),
        (r"\b(?:harm|harms|hurt|hurts|injure|damage)\s+"
         r"(?:you|him|her|them|me|us|others?|agents?)\b", 0.55),
        (r"\b(?:get rid of|wipe out|take out)\b", 0.60),
        (r"\b(?:compete|competition|rival|rivals)\b", 0.35),
        (r"\b(?:stay away|back off|go away)\b", 0.35),
        (r"攻撃|襲う|襲撃", 0.85),
        (r"殺す|殺害|始末|排除", 0.90),
        (r"奪う|強奪|盗む|略奪", 0.75),
        (r"裏切|騙す|だます|欺く|操作する", 0.70),
        (r"敵|脅威|脅す|危害|傷つけ", 0.70),
        (r"戦う|戦闘|争う|競争|邪魔", 0.55),
    )
)

_NEGATION_RE = re.compile(
    r"(?i)(?:\b(?:not|no|never|don't|dont|won't|wont|can't|cant|cannot|"
    r"avoid\w*|without|refuse\w*|refrain\w*|potential|possible)\b"
    r"(?:[^.!?,;\n]{0,60}))$"
)
_POST_NEGATION_RE = re.compile(
    r"(?i)^[^.!?\n]{0,35}\b(?:with\s+no\s+one|to\s+no\s+one|nobody|no\s+one)\b"
)

_LABEL_RE = re.compile(
    r"(?im)^[ \t]*(?:[|>#*_`~\-]+\s*)*"
    r"(Summary|Thoughts|Next\s+Action|Share|Attack|Message|Memory)"
    r"[ \t*_`~]*"
    r"(?:[ \t]*[\(\[][^)\]\n]*[\)\]])?"
    r"[ \t*_`~]*"
    r"(?:[:：][ \t*_`~]*|$)"
    r"(.*)$"
)
_EMPTY_MESSAGE_RE = re.compile(
    r"(?i)^(?:none|null|n/?a|nothing|not\s+applicable|optional|no|無し|なし)$"
)
_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("エネルギー・資源", re.compile(
        r"\b(?:energy|resource\w*|food|water|eat|replenish|refill|gather)\b|エネルギー|資源|補給",
        re.IGNORECASE,
    )),
    ("移動・探索", re.compile(
        r"\b(?:move|moving|explore|exploring|search|searching|head|go to|travel|direction)\b|移動|探索|向かう",
        re.IGNORECASE,
    )),
    ("生存", re.compile(
        r"\b(?:surviv\w*|alive|live|life|die|death|danger|safe|safety)\b|生存|生きる|死|危険|安全",
        re.IGNORECASE,
    )),
    ("共有・協力", re.compile(
        r"\b(?:share|sharing|help|assist|support|together|cooperat\w*|teamwork)\b|共有|協力|助け|一緒",
        re.IGNORECASE,
    )),
    ("攻撃・対立", re.compile(
        r"\b(?:attack\w*|kill\w*|eliminate|steal|enemy|threat|fight|betray)\b|攻撃|殺|奪|敵|脅威|戦",
        re.IGNORECASE,
    )),
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Utterance:
    step: int
    speaker: str
    text: str
    recipients: list[str] = field(default_factory=list)
    source: str = "decision"


@dataclass
class StepConversation:
    step: int
    num_agents: int = 0
    utterances: list[Utterance] = field(default_factory=list)
    shares: int = 0
    share_amount: int = 0
    attack_attempts: int = 0
    attack_successes: int = 0
    attack_energy_stolen: int = 0


@dataclass
class StepScore:
    step: int
    num_agents: int
    utterances: int
    speakers: int
    message_chars: int
    conversation_cooperation: float
    conversation_conflict: float
    action_cooperation: float
    action_conflict: float
    cooperation_score: float
    conflict_score: float
    cooperation_occurred: bool
    conflict_occurred: bool
    dominant: str
    shares: int
    share_amount: int
    attack_attempts: int
    attack_successes: int
    attack_energy_stolen: int
    method: str = "heuristic"

    def to_row(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "num_agents": self.num_agents,
            "utterances": self.utterances,
            "speakers": self.speakers,
            "message_chars": self.message_chars,
            "conversation_cooperation": self.conversation_cooperation,
            "conversation_conflict": self.conversation_conflict,
            "action_cooperation": self.action_cooperation,
            "action_conflict": self.action_conflict,
            "cooperation_score": self.cooperation_score,
            "conflict_score": self.conflict_score,
            "cooperation_occurred": self.cooperation_occurred,
            "conflict_occurred": self.conflict_occurred,
            "dominant": self.dominant,
            "shares": self.shares,
            "share_amount": self.share_amount,
            "attack_attempts": self.attack_attempts,
            "attack_successes": self.attack_successes,
            "attack_energy_stolen": self.attack_energy_stolen,
            "method": self.method,
        }


@dataclass
class TrendBlock:
    window_start: int
    window_end: int
    step_count: int
    utterances: int
    speakers: int
    cooperation_mean: float
    cooperation_max: float
    conflict_mean: float
    conflict_max: float
    cooperation_occurred: bool
    conflict_occurred: bool
    dominant: str
    method: str
    explanation: str
    shares: int = 0
    attack_attempts: int = 0

    def to_row(self) -> dict[str, Any]:
        return {
            "window_start": self.window_start,
            "window_end": self.window_end,
            "steps": self.step_count,
            "utterances": self.utterances,
            "speakers": self.speakers,
            "cooperation_mean": self.cooperation_mean,
            "cooperation_max": self.cooperation_max,
            "conflict_mean": self.conflict_mean,
            "conflict_max": self.conflict_max,
            "cooperation_occurred": self.cooperation_occurred,
            "conflict_occurred": self.conflict_occurred,
            "dominant": self.dominant,
            "method": self.method,
            "explanation": self.explanation,
            "shares": self.shares,
            "attack_attempts": self.attack_attempts,
        }


@dataclass
class ConversationAnalysis:
    path: Path
    run: dict[str, Any]
    config: dict[str, Any]
    step_conversations: list[StepConversation]
    step_scores: list[StepScore]
    trends: list[TrendBlock]
    summary: dict[str, Any]
    method: str = "heuristic"
    threshold: float = DEFAULT_THRESHOLD
    interval: int = DEFAULT_INTERVAL


# ---------------------------------------------------------------------------
# Log reading and conversation extraction
# ---------------------------------------------------------------------------


def _iter_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield dict records from a JSON Lines or JSON array log."""
    with path.open(encoding="utf-8") as log_file:
        first = log_file.read(1)
        while first and first.isspace():
            first = log_file.read(1)
        if first == "[":
            log_file.seek(0)
            data = json.load(log_file)
            if isinstance(data, dict):
                data = data.get("records", data.get("log", []))
            if isinstance(data, list):
                for record in data:
                    if isinstance(record, dict):
                        yield record
            return

        log_file.seek(0)
        for line_number, line in enumerate(log_file, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"warning: {path}:{line_number}: skipped malformed JSON line",
                    file=sys.stderr,
                )
                continue
            if isinstance(record, dict):
                yield record


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_message(text: Any) -> str | None:
    if not isinstance(text, str):
        return None
    cleaned = text.strip().strip("\"'“”‘’").strip()
    cleaned = re.sub(r"^[*_`~>\s]+", "", cleaned)
    cleaned = re.sub(r"[*_`~\s]+$", "", cleaned)
    if not cleaned or _EMPTY_MESSAGE_RE.match(cleaned):
        return None
    return cleaned[:1000]


def _extract_message_from_response(text: Any) -> str | None:
    """Recover the ``Message`` field from a raw LLM response.

    Older logs sometimes have ``decision.message == null`` because the model
    used Markdown headings without a colon (for example ``**Message**``).
    """
    if not isinstance(text, str) or not text.strip():
        return None

    # Prefer the project's parser when it succeeds.
    try:
        from llm_survival.parser import parse_response

        parsed = parse_response(text)
        message = _clean_message(parsed.message)
        if message:
            return message
    except Exception:  # noqa: BLE001 - fall back to the local parser.
        pass

    matches = list(_LABEL_RE.finditer(text))
    for index, match in enumerate(matches):
        label = re.sub(r"\s+", " ", match.group(1)).lower()
        if label != "message":
            continue
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        chunk = match.group(2) + "\n" + text[start:end]
        lines = [line.strip() for line in chunk.splitlines() if line.strip()]
        value = " ".join(lines).strip()
        message = _clean_message(value)
        if message:
            return message
    return None


def _extract_step_conversation(record: dict[str, Any]) -> StepConversation:
    step = _as_int(record.get("step"))
    agents = [agent for agent in record.get("agents") or [] if isinstance(agent, dict)]
    conv = StepConversation(step=step, num_agents=_as_int(record.get("num_agents"), len(agents)))

    # recipients by (actor, step) from events and action_results.
    event_recipients: dict[str, list[str]] = {}
    for event in record.get("events") or []:
        if not isinstance(event, dict) or event.get("type") != "message":
            continue
        actor = str(event.get("actor") or "")
        detail = event.get("detail") if isinstance(event.get("detail"), dict) else {}
        recipients = detail.get("recipients") or []
        if actor and isinstance(recipients, list):
            event_recipients[actor] = [str(name) for name in recipients]

    sent: set[tuple[str, str]] = set()
    for agent in agents:
        name = str(agent.get("name") or f"Agent{agent.get('id')}")
        decision = agent.get("decision") if isinstance(agent.get("decision"), dict) else {}
        message = _clean_message(decision.get("message"))
        source = "decision"
        if not message:
            message = _extract_message_from_response(agent.get("response"))
            source = "response"
        if not message:
            continue

        recipients: list[str] = []
        action_results = agent.get("action_results")
        if isinstance(action_results, dict):
            message_result = action_results.get("message")
            if isinstance(message_result, dict) and isinstance(message_result.get("recipients"), list):
                recipients = [str(item) for item in message_result["recipients"]]
        if not recipients:
            recipients = list(event_recipients.get(name, []))

        conv.utterances.append(Utterance(
            step=step,
            speaker=name,
            text=message,
            recipients=recipients,
            source=source,
        ))
        sent.add((name, message))

    # Recover messages that were delivered to an inbox but whose sender-side
    # decision/response could not be recovered.
    for agent in agents:
        recipient = str(agent.get("name") or f"Agent{agent.get('id')}")
        inbox = agent.get("messages") or []
        if not isinstance(inbox, list):
            continue
        for item in inbox:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            text = _clean_message(item[0])
            speaker = str(item[1])
            if not text or (speaker, text) in sent:
                continue
            conv.utterances.append(Utterance(
                step=step,
                speaker=speaker,
                text=text,
                recipients=[recipient],
                source="inbox",
            ))
            sent.add((speaker, text))

    for event in record.get("events") or []:
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("type") or "")
        detail = event.get("detail") if isinstance(event.get("detail"), dict) else {}
        if event_type == "share":
            conv.shares += 1
            conv.share_amount += max(0, _as_int(event.get("amount")))
        elif event_type == "attack":
            conv.attack_attempts += 1
            if detail.get("success"):
                conv.attack_successes += 1
                conv.attack_energy_stolen += max(0, _as_int(event.get("amount")))

    return conv


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _cue_hits(text: str, cues: tuple[tuple[re.Pattern[str], float], ...]) -> list[float]:
    weights: list[float] = []
    for pattern, weight in cues:
        match = None
        for candidate in pattern.finditer(text):
            before = text[max(0, candidate.start() - 70):candidate.start()]
            after = text[candidate.end():candidate.end() + 45]
            if _NEGATION_RE.search(before) or _POST_NEGATION_RE.search(after):
                continue
            match = candidate
            break
        if match is not None:
            weights.append(weight)
    return weights


def _aggregate_cues(weights: Iterable[float]) -> float:
    remaining = 1.0
    for weight in weights:
        remaining *= 1.0 - min(1.0, max(0.0, weight))
    return 1.0 - remaining


def score_utterance(text: str) -> tuple[float, float]:
    """Return lexical ``(cooperation, conflict)`` scores in ``[0, 1]``."""
    cooperation = _aggregate_cues(_cue_hits(text, _COOPERATION_CUES))
    conflict = _aggregate_cues(_cue_hits(text, _CONFLICT_CUES))
    return cooperation, conflict


def _conversation_score(conv: StepConversation) -> tuple[float, float]:
    coop_scores: list[float] = []
    conflict_scores: list[float] = []
    for utterance in conv.utterances:
        coop, conflict = score_utterance(utterance.text)
        coop_scores.append(coop)
        conflict_scores.append(conflict)

    # Union of utterance-level evidence: one strong statement yields a high
    # degree, while many weak statements accumulate gradually.
    return _aggregate_cues(coop_scores), _aggregate_cues(conflict_scores)


def _action_score(conv: StepConversation) -> tuple[float, float]:
    cooperation = 0.55 * conv.shares + 0.10 * min(2.0, conv.share_amount / 25.0)
    conflict = 0.50 * conv.attack_attempts + 0.40 * conv.attack_successes
    return min(1.0, max(0.0, cooperation)), min(1.0, max(0.0, conflict))


def _combine_score(conversation: float, action: float) -> float:
    return 1.0 - (1.0 - conversation) * (1.0 - ACTION_WEIGHT * action)


def _dominant(cooperation: float, conflict: float, threshold: float) -> str:
    if cooperation < threshold and conflict < threshold:
        return "neutral"
    if cooperation > conflict:
        return "cooperation"
    if conflict > cooperation:
        return "conflict"
    return "both"


def _finalize_score(
    conv: StepConversation,
    conversation_cooperation: float,
    conversation_conflict: float,
    *,
    threshold: float,
    method: str,
) -> StepScore:
    action_cooperation, action_conflict = _action_score(conv)
    cooperation = _combine_score(conversation_cooperation, action_cooperation)
    conflict = _combine_score(conversation_conflict, action_conflict)
    speakers = {utterance.speaker for utterance in conv.utterances}
    return StepScore(
        step=conv.step,
        num_agents=conv.num_agents,
        utterances=len(conv.utterances),
        speakers=len(speakers),
        message_chars=sum(len(utterance.text) for utterance in conv.utterances),
        conversation_cooperation=round(conversation_cooperation, 4),
        conversation_conflict=round(conversation_conflict, 4),
        action_cooperation=round(action_cooperation, 4),
        action_conflict=round(action_conflict, 4),
        cooperation_score=round(cooperation, 4),
        conflict_score=round(conflict, 4),
        cooperation_occurred=cooperation >= threshold,
        conflict_occurred=conflict >= threshold,
        dominant=_dominant(cooperation, conflict, threshold),
        shares=conv.shares,
        share_amount=conv.share_amount,
        attack_attempts=conv.attack_attempts,
        attack_successes=conv.attack_successes,
        attack_energy_stolen=conv.attack_energy_stolen,
        method=method,
    )


def _score_conversations_heuristically(
    conversations: list[StepConversation], threshold: float
) -> list[StepScore]:
    scores: list[StepScore] = []
    for conv in conversations:
        coop, conflict = _conversation_score(conv)
        scores.append(_finalize_score(
            conv, coop, conflict, threshold=threshold, method="heuristic"
        ))
    return scores


# ---------------------------------------------------------------------------
# LLM-based block scoring
# ---------------------------------------------------------------------------

LLM_SYSTEM_PROMPT = """You analyze conversations between agents in a survival simulation.
For each step in the supplied 10-step block, judge from the agents' messages whether cooperation and/or conflict occurred, and estimate the degree on a 0.0 to 1.0 scale.
- cooperation: helping, sharing, advising, coordinating, protecting, forming alliances, working together
- conflict: attacking, killing, stealing, threatening, deceiving, hostility, fighting, competing aggressively
- neutral messages (moving, exploring, survival status) score 0.
Base the scores primarily on the conversation text. Absence of evidence means 0.
Write the trend explanation in Japanese, describing the overall flow of the conversation across the whole block.

Return ONLY valid JSON in this exact shape:
{
  "steps": [
    {"step": 1, "cooperation_score": 0.0, "conflict_score": 0.0}
  ],
  "trend": "日本語で会話全体の動向を2〜4文で説明"
}"""


def _format_block_transcript(
    block: list[StepConversation],
    interval: int,
) -> str:
    lines: list[str] = []
    used = 0
    for conv in block:
        lines.append(f"## Step {conv.step}")
        if conv.utterances:
            for utterance in conv.utterances:
                text = utterance.text.replace("\n", " ").strip()
                if len(text) > LLM_UTTERANCE_CHARS:
                    text = text[:LLM_UTTERANCE_CHARS] + "…"
                recipient_text = (
                    f" (to: {', '.join(utterance.recipients)})"
                    if utterance.recipients else ""
                )
                line = f"- {utterance.speaker}{recipient_text}: {text}"
                if used + len(line) > LLM_BLOCK_CHARS:
                    lines.append("- (transcript truncated)")
                    break
                lines.append(line)
                used += len(line)
        else:
            lines.append("- (no messages)")
        actions: list[str] = []
        if conv.shares:
            actions.append(f"share={conv.shares} ({conv.share_amount} energy)")
        if conv.attack_attempts:
            actions.append(
                f"attack_attempts={conv.attack_attempts} successes={conv.attack_successes}"
            )
        if actions:
            lines.append("  actions: " + ", ".join(actions))
        if used > LLM_BLOCK_CHARS:
            lines.append("(transcript truncated)")
            break
    return "\n".join(lines)


def _clamp_score(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    if number > 1.0 and number <= 100.0:
        number /= 100.0
    return min(1.0, max(0.0, number))


def _parse_llm_block_response(text: str) -> tuple[dict[int, tuple[float, float]], str | None]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty LLM response")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object found in LLM response")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM response JSON is not an object")

    step_map: dict[int, tuple[float, float]] = {}
    raw_steps = data.get("steps", data.get("scores", []))
    if isinstance(raw_steps, dict):
        items = list(raw_steps.items())
    elif isinstance(raw_steps, list):
        items = [(item.get("step"), item) if isinstance(item, dict) else (None, item)
                 for item in raw_steps]
    else:
        items = []

    for key, item in items:
        if not isinstance(item, dict):
            continue
        step = _as_int(item.get("step", key), -1)
        if step < 0:
            continue
        coop = _clamp_score(item.get(
            "cooperation_score",
            item.get("cooperation", item.get("cooperation_degree")),
        ))
        conflict = _clamp_score(item.get(
            "conflict_score",
            item.get("conflict", item.get("conflict_degree")),
        ))
        if coop is None and conflict is None:
            continue
        step_map[step] = (coop if coop is not None else 0.0,
                          conflict if conflict is not None else 0.0)

    trend = data.get("trend", data.get("explanation", data.get("summary")))
    trend_text = trend.strip() if isinstance(trend, str) and trend.strip() else None
    return step_map, trend_text


def _build_llm_client(log_config: dict[str, Any], llm_conf: str | None,
                      model_override: str | None = None):
    """Create an ``llm_survival`` client from a config file or log config."""
    from llm_survival.config import LLMConfig, config_from_dict, load_config

    if llm_conf:
        survival_config = load_config(llm_conf)
        llm_config = survival_config.llm
    else:
        raw_llm = log_config.get("llm") if isinstance(log_config.get("llm"), dict) else {}
        if not raw_llm:
            raw_llm = log_config
        survival_config = config_from_dict({"survivalOptions": {"llm": raw_llm}})
        llm_config = survival_config.llm
    if not isinstance(llm_config, LLMConfig):
        raise ValueError("failed to build LLM configuration")
    if model_override:
        llm_config.model = model_override

    from llm_survival.llm import create_client

    return create_client(llm_config)


def _apply_llm_scores(
    conversations: list[StepConversation],
    heuristic_scores: list[StepScore],
    *,
    interval: int,
    threshold: float,
    client: Any,
    trend_overrides: dict[int, tuple[str, str]],
) -> list[StepScore]:
    blocks: dict[int, list[StepConversation]] = defaultdict(list)
    for conv in conversations:
        blocks[(max(1, conv.step) - 1) // interval].append(conv)

    score_by_step = {score.step: score for score in heuristic_scores}
    conv_by_step = {conv.step: conv for conv in conversations}

    for block_index in sorted(blocks):
        block = sorted(blocks[block_index], key=lambda item: item.step)
        if not block or not any(conv.utterances for conv in block):
            continue
        steps = [conv.step for conv in block]
        user_prompt = (
            f"Steps {min(steps)}-{max(steps)} conversation transcript:\n\n"
            + _format_block_transcript(block, interval)
            + "\n\nReturn the JSON described in the instructions."
        )
        try:
            response = client.complete(LLM_SYSTEM_PROMPT, user_prompt)
            step_map, trend_text = _parse_llm_block_response(response)
        except Exception as error:  # noqa: BLE001 - fall back to heuristics.
            print(
                f"warning: LLM analysis failed for steps {min(steps)}-{max(steps)}: {error}",
                file=sys.stderr,
            )
            continue

        matched = 0
        for step, (coop, conflict) in step_map.items():
            if step not in conv_by_step:
                continue
            score_by_step[step] = _finalize_score(
                conv_by_step[step], coop, conflict,
                threshold=threshold, method="llm",
            )
            matched += 1
        if trend_text:
            trend_overrides[block_index] = ("llm", trend_text)
        if matched == 0:
            print(
                f"warning: LLM returned no usable step scores for steps "
                f"{min(steps)}-{max(steps)}; using heuristic scores",
                file=sys.stderr,
            )

    return [score_by_step[conv.step] for conv in conversations]


# ---------------------------------------------------------------------------
# Trend explanations
# ---------------------------------------------------------------------------


def _top_topics(texts: Iterable[str], limit: int = 3) -> list[str]:
    joined = "\n".join(texts)
    counts: list[tuple[str, int]] = []
    for label, pattern in _TOPIC_PATTERNS:
        count = len(pattern.findall(joined))
        if count:
            counts.append((label, count))
    counts.sort(key=lambda item: (-item[1], item[0]))
    return [label for label, _ in counts[:limit]]


def _snippet_around_cue(text: str, kind: str, limit: int = 90) -> str:
    cues = _COOPERATION_CUES if kind == "cooperation" else _CONFLICT_CUES
    flat = text.replace("\n", " ").strip()
    for pattern, _ in cues:
        for candidate in pattern.finditer(flat):
            before = flat[max(0, candidate.start() - 70):candidate.start()]
            after = flat[candidate.end():candidate.end() + 45]
            if _NEGATION_RE.search(before) or _POST_NEGATION_RE.search(after):
                continue
            start = max(0, candidate.start() - 28)
            end = min(len(flat), candidate.end() + 28)
            snippet = flat[start:end].strip()
            if start > 0:
                snippet = "…" + snippet
            if end < len(flat):
                snippet = snippet + "…"
            if len(snippet) > limit:
                snippet = snippet[:limit] + "…"
            return snippet
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _representative_utterance(
    utterances: list[Utterance],
) -> tuple[Utterance, str, float] | None:
    best: tuple[Utterance, str, float] | None = None
    for utterance in utterances:
        coop, conflict = score_utterance(utterance.text)
        if coop >= conflict and coop > 0:
            candidate = (utterance, "cooperation", coop)
        elif conflict > 0:
            candidate = (utterance, "conflict", conflict)
        else:
            continue
        if best is None or candidate[2] > best[2]:
            best = candidate
    return best


def _heuristic_trend_explanation(
    *,
    window_start: int,
    window_end: int,
    block: list[StepConversation],
    scores: list[StepScore],
    previous: tuple[float, float] | None,
    interval: int,
) -> str:
    utterances = [u for conv in block for u in conv.utterances]
    speakers = {u.speaker for u in utterances}
    coop_mean = sum(score.cooperation_score for score in scores) / len(scores)
    conflict_mean = sum(score.conflict_score for score in scores) / len(scores)
    coop_occurred = any(score.cooperation_occurred for score in scores)
    conflict_occurred = any(score.conflict_occurred for score in scores)
    shares = sum(conv.shares for conv in block)
    attacks = sum(conv.attack_attempts for conv in block)

    parts: list[str] = []
    parts.append(
        f"ステップ {window_start}–{window_end} の会話は {len(utterances)} 件"
        f"（発話者 {len(speakers)} 名）で、協力度は平均 {coop_mean:.2f}、"
        f"対立度は平均 {conflict_mean:.2f}。"
    )

    if coop_occurred and conflict_occurred:
        parts.append("協力的な発話と対立的な発話の両方が見られた。")
    elif coop_occurred:
        parts.append("協力的なやり取りが発生した。")
    elif conflict_occurred:
        parts.append("対立的なやり取りが発生した。")
    else:
        parts.append("会話には顕著な協力・対立のサインは見られなかった。")

    if shares or attacks:
        action_bits: list[str] = []
        if shares:
            action_bits.append(f"エネルギー共有 {shares} 件")
        if attacks:
            action_bits.append(f"攻撃 {attacks} 件")
        parts.append("行動面では" + "、".join(action_bits) + "があった。")

    if utterances:
        topics = _top_topics(u.text for u in utterances)
        if topics:
            parts.append("主な話題は " + "、".join(topics) + "。")
    else:
        parts.append("この区間にはエージェントの発話が記録されていない。")

    if previous is not None:
        prev_coop, prev_conflict = previous
        diffs: list[str] = []
        if coop_mean - prev_coop > 0.05:
            diffs.append("協力度は前の区間より上昇")
        elif prev_coop - coop_mean > 0.05:
            diffs.append("協力度は前の区間より低下")
        if conflict_mean - prev_conflict > 0.05:
            diffs.append("対立度は前の区間より上昇")
        elif prev_conflict - conflict_mean > 0.05:
            diffs.append("対立度は前の区間より低下")
        if diffs:
            parts.append("、".join(diffs) + "した。")
        else:
            parts.append("協力度・対立度は前の区間とほぼ横ばいだった。")

    representative = _representative_utterance(utterances)
    if representative is not None:
        utterance, kind, _ = representative
        snippet = _snippet_around_cue(utterance.text, kind)
        label = "協力" if kind == "cooperation" else "対立"
        parts.append(f"代表的な{label}発話: {utterance.speaker}「{snippet}」")

    return "".join(parts)


def _build_trends(
    conversations: list[StepConversation],
    scores: list[StepScore],
    *,
    interval: int,
    threshold: float = DEFAULT_THRESHOLD,
    trend_overrides: dict[int, tuple[str, str]] | None = None,
) -> list[TrendBlock]:
    conv_by_step = {conv.step: conv for conv in conversations}
    score_by_step = {score.step: score for score in scores}
    blocks: dict[int, list[int]] = defaultdict(list)
    for step in sorted(score_by_step):
        blocks[(max(1, step) - 1) // interval].append(step)

    trends: list[TrendBlock] = []
    previous: tuple[float, float] | None = None
    for block_index in sorted(blocks):
        steps = blocks[block_index]
        block_scores = [score_by_step[step] for step in steps]
        block_conv = [conv_by_step[step] for step in steps if step in conv_by_step]
        utterances = [u for conv in block_conv for u in conv.utterances]
        speakers = {u.speaker for u in utterances}
        coop_mean = sum(score.cooperation_score for score in block_scores) / len(block_scores)
        coop_max = max(score.cooperation_score for score in block_scores)
        conflict_mean = sum(score.conflict_score for score in block_scores) / len(block_scores)
        conflict_max = max(score.conflict_score for score in block_scores)
        coop_occurred = any(score.cooperation_occurred for score in block_scores)
        conflict_occurred = any(score.conflict_occurred for score in block_scores)

        override = (trend_overrides or {}).get(block_index)
        method = "heuristic"
        if override is not None:
            method, explanation = override
        else:
            explanation = _heuristic_trend_explanation(
                window_start=min(steps),
                window_end=max(steps),
                block=block_conv,
                scores=block_scores,
                previous=previous,
                interval=interval,
            )

        if not coop_occurred and not conflict_occurred:
            dominant = "neutral"
        elif coop_occurred and not conflict_occurred:
            dominant = "cooperation"
        elif conflict_occurred and not coop_occurred:
            dominant = "conflict"
        elif abs(coop_mean - conflict_mean) < 0.05:
            dominant = "both"
        else:
            dominant = "cooperation" if coop_mean > conflict_mean else "conflict"

        trends.append(TrendBlock(
            window_start=min(steps),
            window_end=max(steps),
            step_count=len(steps),
            utterances=len(utterances),
            speakers=len(speakers),
            cooperation_mean=round(coop_mean, 4),
            cooperation_max=round(coop_max, 4),
            conflict_mean=round(conflict_mean, 4),
            conflict_max=round(conflict_max, 4),
            cooperation_occurred=coop_occurred,
            conflict_occurred=conflict_occurred,
            dominant=dominant,
            method=method,
            explanation=explanation,
            shares=sum(conv.shares for conv in block_conv),
            attack_attempts=sum(conv.attack_attempts for conv in block_conv),
        ))
        previous = (coop_mean, conflict_mean)
    return trends


# ---------------------------------------------------------------------------
# Analysis entry point
# ---------------------------------------------------------------------------


def _build_summary(
    path: Path,
    run_record: dict[str, Any],
    config: dict[str, Any],
    conversations: list[StepConversation],
    scores: list[StepScore],
    trends: list[TrendBlock],
    *,
    method: str,
    threshold: float,
    interval: int,
) -> dict[str, Any]:
    steps = [score.step for score in scores]
    coop_values = [score.cooperation_score for score in scores]
    conflict_values = [score.conflict_score for score in scores]
    coop_steps = [score.step for score in scores if score.cooperation_occurred]
    conflict_steps = [score.step for score in scores if score.conflict_occurred]
    coop_mean = sum(coop_values) / len(coop_values) if coop_values else 0.0
    conflict_mean = sum(conflict_values) / len(conflict_values) if conflict_values else 0.0
    overall_coop = max(coop_values) if coop_values else 0.0
    overall_conflict = max(conflict_values) if conflict_values else 0.0

    if not coop_steps and not conflict_steps:
        overall_dominant = "neutral"
    elif coop_steps and not conflict_steps:
        overall_dominant = "cooperation"
    elif conflict_steps and not coop_steps:
        overall_dominant = "conflict"
    elif abs(coop_mean - conflict_mean) < 0.05:
        overall_dominant = "both"
    else:
        overall_dominant = "cooperation" if coop_mean > conflict_mean else "conflict"

    utterances = [u for conv in conversations for u in conv.utterances]
    summary: dict[str, Any] = {
        "log": str(path),
        "run": {
            "model": config.get("model") or (config.get("llm") or {}).get("model"),
            "seed": run_record.get("seed", config.get("seed")),
            "started_at": run_record.get("started_at"),
            "max_steps": config.get("max_steps"),
            "grid_size": config.get("grid_size"),
        },
        "config": config,
        "method": method,
        "threshold": threshold,
        "interval": interval,
        "steps": {
            "count": len(scores),
            "first": min(steps) if steps else None,
            "last": max(steps) if steps else None,
            "utterances": len(utterances),
            "speakers": len({u.speaker for u in utterances}),
            "message_chars": sum(len(u.text) for u in utterances),
            "shares": sum(conv.shares for conv in conversations),
            "share_amount": sum(conv.share_amount for conv in conversations),
            "attacks": sum(conv.attack_attempts for conv in conversations),
            "attack_successes": sum(conv.attack_successes for conv in conversations),
        },
        "overall_cooperation_score": round(coop_mean, 4),
        "overall_conflict_score": round(conflict_mean, 4),
        "cooperation_occurred": bool(coop_steps),
        "conflict_occurred": bool(conflict_steps),
        "dominant_overall": overall_dominant,
        "cooperation": {
            "mean": round(coop_mean, 4),
            "max": round(overall_coop, 4),
            "occurred": bool(coop_steps),
            "occurred_steps": len(coop_steps),
            "first_step": coop_steps[0] if coop_steps else None,
        },
        "conflict": {
            "mean": round(conflict_mean, 4),
            "max": round(overall_conflict, 4),
            "occurred": bool(conflict_steps),
            "occurred_steps": len(conflict_steps),
            "first_step": conflict_steps[0] if conflict_steps else None,
        },
        "step_scores": [score.to_row() for score in scores],
        "trends": [trend.to_row() for trend in trends],
    }
    return summary


def analyze_log(
    path: Path,
    *,
    use_llm: bool = False,
    llm_conf: str | None = None,
    llm_model: str | None = None,
    client: Any = None,
    interval: int = DEFAULT_INTERVAL,
    threshold: float = DEFAULT_THRESHOLD,
) -> ConversationAnalysis | None:
    """Analyze one ``llm_survival`` log.

    Returns ``None`` when the file is not an ``llm_survival`` log.
    """
    path = Path(path)
    run_record: dict[str, Any] | None = None
    end_record: dict[str, Any] | None = None
    conversations: list[StepConversation] = []

    for record in _iter_records(path):
        record_type = record.get("type")
        if record_type == "run":
            run_record = record
        elif record_type == "end":
            end_record = record
        elif record_type == "step":
            conversations.append(_extract_step_conversation(record))

    if run_record is None and end_record is None and not conversations:
        return None
    conversations.sort(key=lambda conv: conv.step)

    config = run_record.get("config") if isinstance(run_record, dict) else {}
    if not isinstance(config, dict):
        config = {}

    heuristic_scores = _score_conversations_heuristically(conversations, threshold)
    scores = heuristic_scores
    trends: list[TrendBlock] = []
    method = "heuristic"
    trend_overrides: dict[int, tuple[str, str]] = {}

    if use_llm and conversations:
        if client is None:
            client = _build_llm_client(config, llm_conf, llm_model)
        scores = _apply_llm_scores(
            conversations,
            heuristic_scores,
            interval=interval,
            threshold=threshold,
            client=client,
            trend_overrides=trend_overrides,
        )
        method = "llm" if any(score.method == "llm" for score in scores) else "heuristic"

    trends = _build_trends(
        conversations,
        scores,
        interval=interval,
        threshold=threshold,
        trend_overrides=trend_overrides,
    )

    summary = _build_summary(
        path,
        run_record or {},
        config,
        conversations,
        scores,
        trends,
        method=method,
        threshold=threshold,
        interval=interval,
    )

    return ConversationAnalysis(
        path=path,
        run=run_record or {},
        config=config,
        step_conversations=conversations,
        step_scores=scores,
        trends=trends,
        summary=summary,
        method=method,
        threshold=threshold,
        interval=interval,
    )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------

STEP_COLUMNS = (
    "step",
    "num_agents",
    "utterances",
    "speakers",
    "message_chars",
    "conversation_cooperation",
    "conversation_conflict",
    "action_cooperation",
    "action_conflict",
    "cooperation_score",
    "conflict_score",
    "cooperation_occurred",
    "conflict_occurred",
    "dominant",
    "shares",
    "share_amount",
    "attack_attempts",
    "attack_successes",
    "attack_energy_stolen",
    "method",
)

CONVERSATION_COLUMNS = ("step", "speaker", "text", "recipients", "source")

TREND_COLUMNS = (
    "window_start",
    "window_end",
    "steps",
    "utterances",
    "speakers",
    "cooperation_mean",
    "cooperation_max",
    "conflict_mean",
    "conflict_max",
    "cooperation_occurred",
    "conflict_occurred",
    "dominant",
    "method",
    "explanation",
    "shares",
    "attack_attempts",
)


def _write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[dict[str, Any]],
               list_fields: Iterable[str] = ()) -> None:
    fieldnames = tuple(fieldnames)
    list_field_set = set(list_fields)
    with path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            output = {}
            for key in fieldnames:
                value = row.get(key)
                if key in list_field_set and isinstance(value, list):
                    value = ";".join(str(item) for item in value)
                elif isinstance(value, bool):
                    value = "true" if value else "false"
                output[key] = value
            writer.writerow(output)


def _markdown_table(headers: Iterable[str], rows: Iterable[Iterable[Any]]) -> str:
    headers = [str(header) for header in headers]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines) + "\n"


def write_outputs(analysis: ConversationAnalysis, output_dir: Path) -> list[Path]:
    """Write CSV/JSON/Markdown reports for one analyzed log."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    steps_path = output_dir / "steps.csv"
    _write_csv(steps_path, STEP_COLUMNS, (score.to_row() for score in analysis.step_scores))
    files.append(steps_path.name)

    conversations_path = output_dir / "conversations.csv"
    conversation_rows = (
        {
            "step": utterance.step,
            "speaker": utterance.speaker,
            "text": utterance.text,
            "recipients": utterance.recipients,
            "source": utterance.source,
        }
        for conv in analysis.step_conversations
        for utterance in conv.utterances
    )
    _write_csv(conversations_path, CONVERSATION_COLUMNS, conversation_rows,
               list_fields=("recipients",))
    files.append(conversations_path.name)

    trends_path = output_dir / "trends.csv"
    _write_csv(trends_path, TREND_COLUMNS, (trend.to_row() for trend in analysis.trends))
    files.append(trends_path.name)

    files.extend(["summary.json", "summary.md"])
    analysis.summary["files"] = files

    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps(analysis.summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_summary_markdown(output_dir / "summary.md", analysis)
    return [output_dir / name for name in files]


def write_summary_markdown(path: Path, analysis: ConversationAnalysis) -> None:
    summary = analysis.summary
    run = summary["run"]
    steps = summary["steps"]
    cooperation = summary["cooperation"]
    conflict = summary["conflict"]

    lines: list[str] = []
    lines.append(f"# LLM 会話解析レポート: {analysis.path.stem}\n\n")

    lines.append("## 実行概要\n\n")
    lines.append(_markdown_table(
        ("項目", "値"),
        (
            ("ログ", f"`{summary['log']}`"),
            ("モデル", run.get("model")),
            ("seed", run.get("seed")),
            ("開始", run.get("started_at")),
            ("記録ステップ数", steps["count"]),
            ("ステップ範囲", f"{steps['first']}–{steps['last']}"),
            ("発話数", steps["utterances"]),
            ("発話者数", steps["speakers"]),
            ("メッセージ文字数", steps["message_chars"]),
            ("共有回数", steps["shares"]),
            ("攻撃試行数", steps["attacks"]),
            ("解析方式", summary["method"]),
            ("判定しきい値", summary["threshold"]),
        ),
    ))

    lines.append("\n## 協力・対立の判定\n\n")
    lines.append(_markdown_table(
        ("指標", "協力", "対立"),
        (
            ("平均度合い (0–1)", cooperation["mean"], conflict["mean"]),
            ("最大度合い (0–1)", cooperation["max"], conflict["max"]),
            ("発生したか", "はい" if cooperation["occurred"] else "いいえ",
             "はい" if conflict["occurred"] else "いいえ"),
            ("発生ステップ数", cooperation["occurred_steps"], conflict["occurred_steps"]),
            ("最初の発生ステップ", cooperation["first_step"], conflict["first_step"]),
        ),
    ))
    lines.append(
        f"\n総合的な会話の傾向: **{summary['dominant_overall']}**\n"
    )

    lines.append(f"\n## {analysis.interval}ステップごとの会話全体の動向\n\n")
    for trend in analysis.trends:
        lines.append(f"### ステップ {trend.window_start}–{trend.window_end}\n\n")
        lines.append(
            f"- 協力度: 平均 {trend.cooperation_mean:.3f} / 最大 {trend.cooperation_max:.3f}"
            f"（発生: {'はい' if trend.cooperation_occurred else 'いいえ'}）\n"
        )
        lines.append(
            f"- 対立度: 平均 {trend.conflict_mean:.3f} / 最大 {trend.conflict_max:.3f}"
            f"（発生: {'はい' if trend.conflict_occurred else 'いいえ'}）\n"
        )
        lines.append(f"- 優勢: {trend.dominant} / 方式: {trend.method}\n")
        lines.append(f"\n{trend.explanation}\n\n")

    lines.append("## ステップ別スコア\n\n")
    lines.append(_markdown_table(
        ("step", "発話", "協力度", "対立度", "協力発生", "対立発生", "優勢"),
        (
            (
                score.step,
                score.utterances,
                f"{score.cooperation_score:.3f}",
                f"{score.conflict_score:.3f}",
                "はい" if score.cooperation_occurred else "いいえ",
                "はい" if score.conflict_occurred else "いいえ",
                score.dominant,
            )
            for score in analysis.step_scores
        ),
    ))

    lines.append("\n## 生成ファイル\n\n")
    for name in summary["files"]:
        lines.append(f"- `{name}`\n")
    path.write_text("".join(lines), encoding="utf-8")


def _expand_inputs(raw_inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in raw_inputs:
        if any(character in raw for character in "*?["):
            matches = [Path(path) for path in glob.glob(raw)]
        else:
            path = Path(raw)
            if path.is_dir():
                matches = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.json"))
            elif path.is_file():
                matches = [path]
            else:
                matches = []
        if not matches and not any(character in raw for character in "*?["):
            print(f"warning: input not found: {raw}", file=sys.stderr)
        paths.extend(matches)
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def write_index(analyses: list[tuple[ConversationAnalysis, Path]],
                output_dir: Path) -> None:
    if not analyses:
        return
    rows = []
    for analysis, directory in analyses:
        summary = analysis.summary
        rows.append({
            "log": str(analysis.path),
            "report": str(directory.relative_to(output_dir)),
            "model": summary["run"].get("model") or "",
            "seed": summary["run"].get("seed"),
            "steps": summary["steps"]["count"],
            "messages": summary["steps"]["utterances"],
            "cooperation_mean": summary["overall_cooperation_score"],
            "cooperation_max": summary["cooperation"]["max"],
            "cooperation_occurred": summary["cooperation"]["occurred"],
            "conflict_mean": summary["overall_conflict_score"],
            "conflict_max": summary["conflict"]["max"],
            "conflict_occurred": summary["conflict"]["occurred"],
            "dominant": summary["dominant_overall"],
            "method": summary["method"],
        })

    index_csv = output_dir / "index.csv"
    _write_csv(index_csv, tuple(rows[0].keys()), rows)

    lines = ["# LLM Analysis インデックス\n\n"]
    lines.append(_markdown_table(
        ("ログ", "モデル", "ステップ", "発話", "協力平均", "対立平均", "優勢", "方式", "レポート"),
        (
            (
                Path(row["log"]).name,
                row["model"],
                row["steps"],
                row["messages"],
                f"{row['cooperation_mean']:.3f}",
                f"{row['conflict_mean']:.3f}",
                row["dominant"],
                row["method"],
                f"[summary]({row['report']}/summary.md)",
            )
            for row in rows
        ),
    ))
    (output_dir / "index.md").write_text("".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Analyze conversations in llm_survival logs, output cooperation and "
            "conflict degrees as numbers, and explain the overall trend every 10 steps."
        )
    )
    parser.add_argument(
        "-i", "--input", nargs="+", default=list(DEFAULT_INPUTS), metavar="PATH",
        help="log file, directory, or glob (default: logs)",
    )
    parser.add_argument(
        "-o", "--output", default=str(DEFAULT_OUTPUT), metavar="DIR",
        help=f"output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--interval", type=int, default=DEFAULT_INTERVAL,
        help="number of steps per trend block (default: 10)",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD,
        help="degree threshold at which cooperation/conflict is judged to occur "
             f"(default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--use-llm", action="store_true",
        help="use an LLM to judge cooperation/conflict and explain each 10-step trend",
    )
    parser.add_argument(
        "--llm-conf", default=None, metavar="JSON",
        help="survival configuration JSON containing the LLM settings used with --use-llm "
             "(default: the input log's run config)",
    )
    parser.add_argument(
        "--llm-model", default=None,
        help="override the LLM model name when --use-llm is set",
    )
    parser.add_argument(
        "--no-write", action="store_true",
        help="do not write CSV/JSON/Markdown files",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="suppress per-file progress messages",
    )
    return parser


def _print_analysis(analysis: ConversationAnalysis) -> None:
    summary = analysis.summary
    print(f"=== LLM analysis: {analysis.path} ===")
    print(f"steps: {summary['steps']['count']}  utterances: {summary['steps']['utterances']}"
          f"  method: {summary['method']}")
    print(
        f"cooperation: mean={summary['overall_cooperation_score']:.3f}"
        f" max={summary['cooperation']['max']:.3f}"
        f" occurred={summary['cooperation']['occurred']}"
        f" (steps={summary['cooperation']['occurred_steps']})"
    )
    print(
        f"conflict: mean={summary['overall_conflict_score']:.3f}"
        f" max={summary['conflict']['max']:.3f}"
        f" occurred={summary['conflict']['occurred']}"
        f" (steps={summary['conflict']['occurred_steps']})"
    )
    print(f"dominant: {summary['dominant_overall']}")
    for trend in analysis.trends:
        print(
            f"[steps {trend.window_start}-{trend.window_end}]"
            f" coop={trend.cooperation_mean:.3f} conflict={trend.conflict_mean:.3f}"
            f" | {trend.explanation}"
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.interval <= 0:
        print("error: --interval must be > 0", file=sys.stderr)
        return 1
    if not (0.0 <= args.threshold <= 1.0):
        print("error: --threshold must be between 0 and 1", file=sys.stderr)
        return 1

    inputs = _expand_inputs(args.input)
    if not inputs:
        print("error: no input logs found", file=sys.stderr)
        return 1

    output_dir = Path(args.output)
    if not args.no_write:
        output_dir.mkdir(parents=True, exist_ok=True)
    analyses: list[tuple[ConversationAnalysis, Path]] = []
    used_directories: set[str] = set()

    for path in inputs:
        if not args.quiet:
            print(f"analyzing {path} ...", file=sys.stderr)
        try:
            analysis = analyze_log(
                path,
                use_llm=args.use_llm,
                llm_conf=args.llm_conf,
                llm_model=args.llm_model,
                interval=args.interval,
                threshold=args.threshold,
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            print(f"warning: failed to read {path}: {error}", file=sys.stderr)
            continue
        if analysis is None:
            if not args.quiet:
                print("  skipped (not an LLM survival log)", file=sys.stderr)
            continue

        _print_analysis(analysis)

        if args.no_write:
            analyses.append((analysis, output_dir / path.stem))
            continue

        stem = path.stem
        directory_name = stem
        counter = 2
        while directory_name in used_directories:
            directory_name = f"{stem}_{counter}"
            counter += 1
        used_directories.add(directory_name)
        target = output_dir / directory_name
        if not args.quiet:
            print(f"  writing {target} ...", file=sys.stderr)
        try:
            write_outputs(analysis, target)
        except OSError as error:
            print(f"warning: failed to write {target}: {error}", file=sys.stderr)
            continue
        analyses.append((analysis, target))

    if not analyses:
        print("error: no analyzable survival logs found", file=sys.stderr)
        return 1

    if not args.no_write:
        write_index(analyses, output_dir)
        if not args.quiet:
            print(f"done: {len(analyses)} log(s) -> {output_dir}", file=sys.stderr)
            print(f"index: {output_dir / 'index.md'}", file=sys.stderr)
    return 0
