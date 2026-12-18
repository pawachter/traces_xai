#!/usr/bin/env python3
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ["TRACES_REPO"] = str(ROOT)
sys.path.insert(0, str(ROOT / "src"))
from traces_xai.runner import main

if __name__ == "__main__":
    main()
