from pathlib import Path
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT
from rollout import main

if __name__ == '__main__':
    main(memory_fraction=.425, max_sequences=48, ready_path=ROOT/'engine-ready.json')
