# This script the long format filename and simplifies it

import re
import os
from pathlib import Path

# folder loaction
DATA_DIR = Path("/Users/ewellmeyer/Documents/research/IMERG/day")

# regex to capture date, S-time and E-time
pattern = re.compile(r"3IMERG\.(\d{8})-S(\d{6})-E(\d{6})")

for p in DATA_DIR.iterdir():
    fname = p.name
    m = pattern.search(fname)
    if not m:
        # skip anything that doesn’t match
        continue

    date, start, end = m.groups()
    new_name = f"IMERG.{date}-S{start}-E{end}.nc4"
    new_path = p.with_name(new_name)
    
    # rename on disk
    p.rename(new_path)
    print(f"{fname}  →  {new_name}")
