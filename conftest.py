# conftest.py
"""Put the package source root on sys.path so `import ship_ess` resolves during
tests even when the package is not pip-installed (the sandbox has no network)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
