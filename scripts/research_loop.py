#!/usr/bin/env python3
"""Shim — delegates to the ``scripts.research_loop`` package.

Usage:
    PYTHONPATH=./src python scripts/research_loop.py [OPTIONS]
"""
import os
import sys

# Ensure the project root is on sys.path so that ``scripts.research_loop``
# resolves as a package even when this file is invoked directly.
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from scripts.research_loop.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
