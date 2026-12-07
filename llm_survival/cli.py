"""Command-line entry point for the LLM survival simulation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config
from .engine import SurvivalEngine
from .llm import HeuristicMockClient, MockClient, ReplayClient, create_client


DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "survival_default.json"

MOCK_RESPONSE = """Summary: I will stay and observe.
Thoughts: Staying is safe.
Next Action: stay
Share: none
Attack: none
Message: none
Memory: I stayed in place.
"""


def make_mock_client(policy: str, response: str | None):
    """Build the dry-run client selected by --mock-policy/--mock-response."""
    if response is not None:
        return MockClient(response)
    if policy == "heuristic":
        return HeuristicMockClient()
    return MockClient(MOCK_RESPONSE)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the LLM survival simulation.")
    parser.add_argument("-c", "--conf", default=str(DEFAULT_CONFIG),
                        help="path to the survival configuration JSON")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="override max_steps from the configuration")
    parser.add_argument("--seed", type=int, default=None,
                        help="override the random seed")
    parser.add_argument("--logfile", default=None,
                        help="override the log file path")
    parser.add_argument("--no-log", action="store_true", help="disable logging")
    parser.add_argument("--log-format", choices=("jsonl", "json"), default=None,
                        help="override the log format")
    parser.add_argument("--replay-log", default=None,
                        help="replay LLM responses from a previous JSONL log")
    parser.add_argument("--mock", action="store_true",
                        help="use a deterministic mock LLM instead of an API")
    parser.add_argument("--mock-policy", choices=("heuristic", "stay"), default="heuristic",
                        help="mock behavior when --mock-response is omitted (default: heuristic)")
    parser.add_argument("--mock-response", default=None, metavar="TEXT",
                        help="fixed response text used by --mock (overrides --mock-policy)")
    parser.add_argument("--gui", action="store_true",
                        help="open the Tkinter GUI instead of running headless")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.conf)

    if args.max_steps is not None:
        config.max_steps = max(0, args.max_steps)
    if args.seed is not None:
        config.seed = args.seed
    if args.no_log:
        config.logfile = None
    elif args.logfile is not None:
        config.logfile = args.logfile
    if args.log_format is not None:
        config.log_format = args.log_format

    if args.gui:
        from .gui import launch_gui

        if args.replay_log:
            client_factory = lambda cfg: ReplayClient(args.replay_log)
        elif args.mock:
            client_factory = lambda cfg: make_mock_client(
                args.mock_policy, args.mock_response
            )
        else:
            client_factory = lambda cfg: create_client(cfg.llm)
        try:
            return launch_gui(config, args.conf, client_factory)
        except RuntimeError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1

    if args.replay_log:
        client = ReplayClient(args.replay_log)
    elif args.mock:
        client = make_mock_client(args.mock_policy, args.mock_response)
    else:
        client = create_client(config.llm)

    print("=== LLM survival configuration ===")
    print(f"task: {config.task}")
    print(f"grid_size: {config.grid_size}")
    print(f"max_steps: {config.max_steps}")
    print(f"agents: {config.n_initial_agents}")
    print(f"model: {config.llm.model}")
    print(f"logfile: {config.logfile}")

    engine = SurvivalEngine(config, client)
    result = engine.run()
    print("=== Simulation result ===")
    print(f"reason: {result['reason']}")
    print(f"step: {result['step']}")
    print(f"population: {result['population']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
