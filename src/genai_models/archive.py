import glob
import os
import re

def step_of(path: str) -> int:
    return int(re.search('(\\d+)\\.pt$', path).group(1))

def snapshots(run: str, pattern: str) -> list:
    return sorted(glob.glob(os.path.join(run, pattern)), key=step_of)
