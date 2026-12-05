"""Shared helpers for the scripts (makes `deblur` importable without installing)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deblur.wiener import WienerParams  # noqa: E402


def load_wiener_params(path: str | None) -> WienerParams:
    p = Path(path) if path else ROOT / "configs" / "wiener.json"
    if p.exists():
        d = json.loads(p.read_text())
        print(f"[wiener] params from {p}: {d}")
        return WienerParams.from_dict(d)
    print("[wiener] using default params (run scripts/tune_lambda.py to tune lambda)")
    return WienerParams()
