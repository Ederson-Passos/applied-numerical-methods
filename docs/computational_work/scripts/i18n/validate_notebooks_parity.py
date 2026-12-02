"""
Validate structural, code, and output parity between:
  - docs/computational_work/scripts/implementation.ipynb (canonical)
  - docs/computational_work/scripts/implementation.pt-BR.ipynb
  - docs/computational_work/scripts/implementation.en.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "docs/computational_work/scripts"

canon = json.loads((NB_DIR / "implementation.ipynb").read_text(encoding="utf-8"))
pt_nb = json.loads((NB_DIR / "implementation.pt-BR.ipynb").read_text(encoding="utf-8"))
en_nb = json.loads((NB_DIR / "implementation.en.ipynb").read_text(encoding="utf-8"))

assert len(canon["cells"]) == len(pt_nb["cells"]) == len(en_nb["cells"]), "Cell count mismatch"

for idx, (c_cell, p_cell, e_cell) in enumerate(zip(canon["cells"], pt_nb["cells"], en_nb["cells"])):
    assert c_cell["cell_type"] == p_cell["cell_type"] == e_cell["cell_type"], f"Cell {idx} type mismatch"
    if c_cell["cell_type"] == "code":
        assert c_cell["source"] == p_cell["source"] == e_cell["source"], f"Code mismatch at cell {idx}"
        assert len(c_cell.get("outputs", [])) == len(p_cell.get("outputs", [])) == len(e_cell.get("outputs", [])), (
            f"Output count mismatch at cell {idx}"
        )
    elif c_cell["cell_type"] == "markdown":
        assert "".join(p_cell.get("source", [])).strip(), f"Empty pt-BR markdown at cell {idx}"
        assert "".join(e_cell.get("source", [])).strip(), f"Empty en markdown at cell {idx}"

print(f"NOTEBOOK PARITY OK: {len(canon['cells'])} cells verified across canonical, pt-BR, and en notebooks.")
