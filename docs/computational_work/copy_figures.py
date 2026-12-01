#!/usr/bin/env python3
"""Copy the exact PDF figure assets from a local clone of the project repository."""
from pathlib import Path
import shutil, sys

if len(sys.argv) != 2:
    raise SystemExit("Uso: python copy_figures.py /caminho/para/applied-numerical-methods")
repo = Path(sys.argv[1]).expanduser().resolve()
dest = Path(__file__).resolve().parent / "figures"
root = repo / "docs" / "computational_work" / "figures"
names = [x.strip() for x in (dest / "FIGURES_REQUIRED.txt").read_text().splitlines() if x.strip()]
missing = []
for name in names:
    candidates = [root / name, root / "results" / name]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        missing.append(name)
    else:
        shutil.copy2(src, dest / name)
if missing:
    raise SystemExit("Figuras ausentes no clone local:\\n" + "\\n".join(missing))
print(f"{len(names)} figuras copiadas para {dest}")
