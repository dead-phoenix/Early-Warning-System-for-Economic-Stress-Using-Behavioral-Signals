from __future__ import annotations

from pathlib import Path
import sys
import runpy

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    # Run existing EDA script for backward compatibility.
    runpy.run_path("eda/eda.py", run_name="__main__")


if __name__ == "__main__":
    main()

