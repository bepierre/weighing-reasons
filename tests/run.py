"""Run every test_* function in tests/ (a stand-in for pytest where it is not installed): python tests/run.py"""
import importlib.util
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
failed = 0
for f in sorted(Path(__file__).parent.glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(f.stem, f); mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in [n for n in dir(mod) if n.startswith("test_")]:
        try:
            getattr(mod, name)(); print("ok  ", f.stem, name)
        except Exception:
            failed += 1; print("FAIL", f.stem, name); traceback.print_exc()
sys.exit(failed > 0)
