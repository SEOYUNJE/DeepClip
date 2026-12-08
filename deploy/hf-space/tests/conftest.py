import sys
from pathlib import Path

# app.py lives one level above the tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
