#!/usr/bin/env python3
"""Command-line entry point for the ``llm_analysis`` package.

This thin wrapper allows both::

    python3 llm_analysis.py --input logs/survival_ollama.jsonl
    python3 -m llm_analysis --input logs/survival_ollama.jsonl
"""

import sys

from llm_analysis import main


if __name__ == "__main__":
    sys.exit(main())
