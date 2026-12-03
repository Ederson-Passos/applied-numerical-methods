"""Check that localized website, notebook, README, and LaTeX figure links resolve.

This is a static audit. It does not execute notebooks or regenerate data.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[4]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".gif", ".pdf"}
MARKDOWN_LINK = re.compile(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]*\]\(([^)]+)\)")
HTML_IMAGE = re.compile(
    r"(?:src|data-hydro-src)\s*=\s*['\"]([^'\"]+)['\"]", re.IGNORECASE
)


def is_image(value: str) -> bool:
    return Path(urlsplit(value).path).suffix.lower() in IMAGE_SUFFIXES


def audit_target_language(
    *, language: str, target: Path, reference: str, label: str, errors: list[str]
) -> None:
    normalized = target.resolve().as_posix()
    figure_marker = "/docs/computational_work/figures/"
    if figure_marker not in normalized:
        return
    relative = normalized.split(figure_marker, 1)[1]
    if relative.startswith("pictures/"):
        return  # The sole shared figure is the language-neutral frontispiece.
    if relative.startswith(f"{language}/"):
        return
    if language == "en" and relative.startswith("pt-BR/"):
        english_relative = relative[len("pt-BR/"):]
        english_target = ROOT / "docs/computational_work/figures/en" / english_relative
        if not english_target.is_file():
            return  # Explicit Portuguese fallback while an English asset is absent.
        errors.append(
            f"{label}: Portuguese fallback used although an English figure exists: {reference}"
        )
        return
    errors.append(f"{label}: reference bypasses {language} figure assets: {reference}")


def audit_localized_ref(
    *, language: str, owner: Path, reference: str, label: str, errors: list[str]
) -> None:
    path = urlsplit(reference).path
    if not path or path.startswith(("https://", "http://", "data:")):
        return
    target = (owner.parent / path).resolve()
    if not target.is_file():
        errors.append(f"{label}: missing image/PDF: {reference}")
        return
    audit_target_language(
        language=language,
        target=target,
        reference=reference,
        label=label,
        errors=errors,
    )


def refs_in_text(source: str) -> list[str]:
    refs = []
    for match in MARKDOWN_LINK.finditer(source):
        ref = match.group(1) or match.group(2)
        if is_image(ref):
            refs.append(ref)
    refs.extend(ref for ref in HTML_IMAGE.findall(source) if is_image(ref))
    return refs


def audit_quarto(errors: list[str]) -> tuple[int, int]:
    total = 0
    for language in ("en", "pt-BR"):
        base = ROOT / language
        for source_path in sorted(base.rglob("*.qmd")):
            source = source_path.read_text(encoding="utf-8")
            for ref in refs_in_text(source):
                total += 1
                audit_localized_ref(
                    language=language,
                    owner=source_path,
                    reference=ref,
                    label=source_path.relative_to(ROOT).as_posix(),
                    errors=errors,
                )
    return total, 0


def audit_notebooks(errors: list[str]) -> int:
    import json

    total = 0
    for language, filename in (
        ("en", "implementation.en.ipynb"),
        ("pt-BR", "implementation.pt-BR.ipynb"),
    ):
        path = ROOT / "docs/computational_work/scripts" / filename
        notebook = json.loads(path.read_text(encoding="utf-8"))
        if notebook.get("metadata", {}).get("lang") != language:
            errors.append(f"{filename}: notebook metadata.lang is not {language}")
        for index, cell in enumerate(notebook.get("cells", [])):
            if cell.get("cell_type") != "markdown":
                continue
            text = cell.get("source", "")
            if isinstance(text, list):
                text = "".join(text)
            for ref in refs_in_text(text):
                total += 1
                audit_localized_ref(
                    language=language,
                    owner=path,
                    reference=ref,
                    label=f"{filename} cell {index}",
                    errors=errors,
                )
    return total


def audit_readmes(errors: list[str]) -> int:
    total = 0
    for language, filename in (("en", "README.md"), ("pt-BR", "README.pt-BR.md")):
        path = ROOT / filename
        for ref in refs_in_text(path.read_text(encoding="utf-8")):
            total += 1
            audit_localized_ref(
                language=language,
                owner=path,
                reference=ref,
                label=filename,
                errors=errors,
            )
    return total


def audit_latex(errors: list[str]) -> int:
    total = 0
    for language in ("en", "pt-BR"):
        manuscript = ROOT / "docs/manuscript" / language
        main = manuscript / "main.tex"
        source = main.read_text(encoding="utf-8")
        graphic_paths = re.findall(r"\\graphicspath\s*\{((?:\{[^}]*\})+)\}", source)
        search_dirs = []
        for group in graphic_paths:
            for raw in re.findall(r"\{([^{}]+)\}", group):
                search_dirs.append((main.parent / raw).resolve())

        if not any(f"figures/{language}" in p.as_posix() for p in search_dirs):
            errors.append(f"{main.relative_to(ROOT)}: graphicspath is not localized")

        for tex in sorted(manuscript.rglob("*.tex")):
            text = tex.read_text(encoding="utf-8")
            for ref in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
                total += 1
                path = Path(ref)
                candidates = []
                if path.suffix:
                    candidates = [tex.parent / path]
                    candidates.extend(directory / path for directory in search_dirs)
                else:
                    candidates = [tex.parent / f"{ref}{ext}" for ext in (".pdf", ".png", ".jpg")]
                    candidates.extend(
                        directory / f"{ref}{ext}"
                        for directory in search_dirs
                        for ext in (".pdf", ".png", ".jpg")
                    )
                resolved = next(
                    (
                        candidate.resolve()
                        for candidate in candidates
                        if candidate.is_file()
                    ),
                    None,
                )
                if resolved is None:
                    errors.append(f"{tex.relative_to(ROOT)}: missing localized figure: {ref}")
                    continue
                audit_target_language(
                    language=language,
                    target=resolved,
                    reference=ref,
                    label=tex.relative_to(ROOT).as_posix(),
                    errors=errors,
                )
    return total


def main() -> int:
    errors: list[str] = []
    qmd_total, _ = audit_quarto(errors)
    notebook_total = audit_notebooks(errors)
    readme_total = audit_readmes(errors)
    latex_total = audit_latex(errors)
    print(
        "Figure references checked: "
        f"Quarto={qmd_total}, notebooks={notebook_total}, "
        f"READMEs={readme_total}, LaTeX={latex_total}."
    )
    if errors:
        print("FIGURE LOCALIZATION FAILED:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("FIGURE LOCALIZATION OK: references resolve to the matching language assets.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
