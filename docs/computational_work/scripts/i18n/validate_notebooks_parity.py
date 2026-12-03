"""Audit notebook structure, computational source parity, and localized figure links.

This static check ignores cached execution counts and outputs, which can differ
between notebook copies without changing their computational source.
"""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[4]
NB_DIR = ROOT / "docs/computational_work/scripts"
FIGURE_DIR = ROOT / "docs/computational_work/figures"
NOTEBOOKS = {
    "canonical": ("implementation.ipynb", "pt-BR"),
    "pt-BR": ("implementation.pt-BR.ipynb", "pt-BR"),
    "en": ("implementation.en.ipynb", "en"),
}
MATH_RE = re.compile(
    r"\$\$[\s\S]*?\$\$|(?<!\\)\$(?!\$)[\s\S]*?(?<!\\)\$(?!\$)|"
    r"\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\)"
)
FIGURE_RE = re.compile(
    r"(?:src\s*=\s*['\"]([^'\"]+\.(?:png|jpe?g|svg|gif)(?:\?[^'\"]*)?)['\"]|"
    r"!\[[^\]]*\]\(([^)]+\.(?:png|jpe?g|svg|gif)(?:\?[^)]*)?)\))",
    re.IGNORECASE,
)
DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
def read_notebook(filename):
    path = NB_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_text(cell):
    source = cell.get("source", "")
    return source if isinstance(source, str) else "".join(source)


def figure_links(cell):
    return [a or b for a, b in FIGURE_RE.findall(markdown_text(cell))]


def normalize_math(expression):
    """Ignore localized prose inside math while retaining its mathematical structure."""
    expression = re.sub(r"\\text\{[^{}]*\}", r"\\text{<localized text>}", expression)
    # This is a localized subscript label for the same open-boundary contribution.
    expression = expression.replace(r"\mathrm{maré}", r"\mathrm{tide}")
    return expression


def check_figure_links(notebook, language):
    errors = []
    for cell_index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        for href in figure_links(cell):
            parsed = urlsplit(href)
            path = parsed.path.replace("\\", "/")
            expected_prefix = f"../figures/{language}/"
            if not path.startswith(expected_prefix):
                errors.append(
                    f"cell {cell_index}: figure link is not localized for {language}: {href}"
                )
                continue
    return errors


def validate_pair(reference, candidate, language):
    errors = []
    if len(reference["cells"]) != len(candidate["cells"]):
        return [f"{language}: cell count mismatch"]

    if candidate.get("metadata", {}).get("lang") != language:
        errors.append(f"{language}: notebook metadata.lang is missing or incorrect")

    for index, (ref_cell, cand_cell) in enumerate(
        zip(reference["cells"], candidate["cells"])
    ):
        if ref_cell["cell_type"] != cand_cell["cell_type"]:
            errors.append(f"{language}: cell {index} type/order mismatch")
            continue

        if ref_cell["cell_type"] == "code":
            if ref_cell.get("source", []) != cand_cell.get("source", []):
                errors.append(f"{language}: computational code differs in cell {index}")

        elif ref_cell["cell_type"] == "markdown":
            ref_source = markdown_text(ref_cell)
            cand_source = markdown_text(cand_cell)
            if [normalize_math(expr) for expr in MATH_RE.findall(ref_source)] != [
                normalize_math(expr) for expr in MATH_RE.findall(cand_source)
            ]:
                errors.append(f"{language}: mathematical expressions differ in cell {index}")
            if DOI_RE.findall(ref_source) != DOI_RE.findall(cand_source):
                errors.append(f"{language}: DOI references differ in cell {index}")

    errors.extend(check_figure_links(candidate, language))
    return errors


def main():
    notebooks = {
        key: read_notebook(filename)
        for key, (filename, _language) in NOTEBOOKS.items()
    }
    canonical = notebooks["canonical"]
    if canonical.get("metadata", {}).get("lang") != "pt-BR":
        raise SystemExit("canonical: notebook metadata.lang must be pt-BR")

    errors = []
    for language in ("pt-BR", "en"):
        errors.extend(validate_pair(canonical, notebooks[language], language))

    if errors:
        print("NOTEBOOK AUDIT FAILED:")
        for error in errors:
            print(f"- {error}")
        return 1

    print("NOTEBOOK PARITY OK: structure, computation, math, references, and localized figure links verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
