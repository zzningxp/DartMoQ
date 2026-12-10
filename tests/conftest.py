"""Test bootstrap: make the src/ layout importable without installation.

Tests import project modules flat (e.g. ``from benchmark_resident_gpu import ...``),
which requires the source root on ``sys.path``.
"""

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
