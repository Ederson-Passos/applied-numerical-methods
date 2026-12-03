"""Audit notebook structure, computational parity, and localized figure links.

This check reads the notebooks only. It never executes cells.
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
MEDIA_MIMES = {"image/png", "image/jpeg", "image/svg+xml"}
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
# These English notebook cells still embed the Portuguese figure output because
# no English render exists for the corresponding visualization. Keep this list
# explicit so new identical outputs cannot silently pass the localization audit.
DOCUMENTED_PT_FALLBACK_EN_MEDIA = {
    (10, 0), (11, 0), (39, 0), (43, 0), (94, 0), (103, 0), (103, 1),
    (120, 0), (122, 0), (124, 0), (126, 0), (129, 0), (131, 0), (131, 1),
    (132, 0), (133, 0), (135, 0), (137, 0), (138, 0), (148, 0), (158, 0),
    (166, 0), (171, 0), (183, 0), (197, 0), (211, 0), (217, 0), (248, 0),
    (249, 0), (250, 0), (276, 0), (277, 0), (278, 0), (279, 0), (281, 0),
    (286, 0), (307, 0), (322, 0), (323, 0), (330, 0),
}


def read_notebook(filename):
    path = NB_DIR / filename
    return json.loads(path.read_text(encoding="utf-8"))


def markdown_text(cell):
    source = cell.get("source", "")
    return source if isinstance(source, str) else "".join(source)


def media_types(cell):
    return [
        mime
        for output in cell.get("outputs", [])
        for mime in output.get("data", {})
        if mime in MEDIA_MIMES
    ]


def non_media_outputs(cell):
    normalized = []
    for output in cell.get("outputs", []):
        item = dict(output)
        # Execution counts are notebook run metadata, not computational output.
        item.pop("execution_count", None)
        if "data" in item:
            item["data"] = {
                mime: value
                for mime, value in item["data"].items()
                if mime not in MEDIA_MIMES
            }
        normalized.append(item)
    return normalized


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
            localized_prefix = f"../figures/{language}/"
            fallback_prefix = "../figures/pt-BR/"
            if path.startswith(localized_prefix):
                relative = path[len(localized_prefix):]
            elif language == "en" and path.startswith(fallback_prefix):
                relative = path[len(fallback_prefix):]
                english_asset = FIGURE_DIR / "en" / relative
                if english_asset.is_file():
                    errors.append(
                        f"cell {cell_index}: Portuguese fallback used although an "
                        f"English figure exists: {href}"
                    )
                    continue
            else:
                errors.append(
                    f"cell {cell_index}: figure link is not localized for {language}: {href}"
                )
                continue
            local_path = (NB_DIR / path).resolve()
            if not local_path.is_file():
                errors.append(f"cell {cell_index}: missing figure file: {href}")
    return errors


def validate_pair(reference, candidate, language):
    errors = []
    if len(reference["cells"]) != len(candidate["cells"]):
        return [f"{language}: cell count mismatch"]

    if candidate.get("metadata", {}).get("lang") != language:
        errors.append(f"{language}: notebook metadata.lang is missing or incorrect")

    identical_media = 0
    total_media = 0
    undocumented_identical_media = []
    for index, (ref_cell, cand_cell) in enumerate(
        zip(reference["cells"], candidate["cells"])
    ):
        if ref_cell["cell_type"] != cand_cell["cell_type"]:
            errors.append(f"{language}: cell {index} type/order mismatch")
            continue

        if ref_cell["cell_type"] == "code":
            if ref_cell.get("source", []) != cand_cell.get("source", []):
                errors.append(f"{language}: computational code differs in cell {index}")
            if len(ref_cell.get("outputs", [])) != len(cand_cell.get("outputs", [])):
                errors.append(f"{language}: output count differs in cell {index}")
            elif non_media_outputs(ref_cell) != non_media_outputs(cand_cell):
                errors.append(f"{language}: textual/numerical outputs differ in cell {index}")

            ref_media = [
                output.get("data", {})
                for output in ref_cell.get("outputs", [])
                for mime in output.get("data", {})
                if mime in MEDIA_MIMES
            ]
            cand_media = [
                output.get("data", {})
                for output in cand_cell.get("outputs", [])
                for mime in output.get("data", {})
                if mime in MEDIA_MIMES
            ]
            if len(ref_media) != len(cand_media):
                errors.append(f"{language}: image output count differs in cell {index}")
            else:
                for media_index, (ref_data, cand_data) in enumerate(
                    zip(ref_media, cand_media)
                ):
                    total_media += 1
                    if ref_data == cand_data:
                        identical_media += 1
                        if language == "en" and (
                            index,
                            media_index,
                        ) not in DOCUMENTED_PT_FALLBACK_EN_MEDIA:
                            undocumented_identical_media.append((index, media_index))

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
    print(
        f"{language}: {len(reference['cells'])} cells; "
        f"{total_media - identical_media}/{total_media} embedded image outputs differ from canonical."
    )
    if undocumented_identical_media:
        cells = sorted({cell for cell, _media in undocumented_identical_media})
        errors.append(
            f"en: {len(undocumented_identical_media)} embedded image outputs are "
            f"byte-identical to Portuguese media without a documented Portuguese "
            f"fallback exception (cells {cells})"
        )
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

    print("NOTEBOOK PARITY OK: structure, computation, outputs, math, references, and figure links verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
