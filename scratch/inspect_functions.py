import json
from pathlib import Path

nb_path = Path("docs/computational_work/scripts/implementation.ipynb")
with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

for c_idx in [58, 62, 68, 76, 99, 100, 182, 186, 189]:
    cell = nb["cells"][c_idx]
    print(f"==================== CELL {c_idx} (id={cell.get('id')}) ====================")
    print("".join(cell.get("source", []))[:500])
    print()
