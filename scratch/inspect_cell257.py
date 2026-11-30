import json
from pathlib import Path

nb_path = Path("docs/computational_work/scripts/implementation.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

cell = nb["cells"][257]
print("".join(cell.get("source", [])))
