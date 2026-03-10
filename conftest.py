"""
conftest.py
===========
Pytest configuration for Intelli-Credit.

Adds the project root to sys.path so all source packages can be imported
without ``pip install -e .`` or any extra PYTHONPATH setup.
"""
import sys
from pathlib import Path

# Project root is the directory containing this file
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
