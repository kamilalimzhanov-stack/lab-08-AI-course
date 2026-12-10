"""Make the repository root importable when the tests are run as plain ``pytest``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
