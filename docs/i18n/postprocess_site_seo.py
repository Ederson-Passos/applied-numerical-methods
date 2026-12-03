"""
Post-render static HTML enhancer for the bilingual Quarto scientific website.

Runs after `quarto render en` and `quarto render pt-BR` to guarantee:
  1. Static `<link rel="canonical">` and `<link rel="alternate" hreflang="en|pt-BR|x-default">`
     metadata in `<head>` of every localized HTML page.
  2. Exact section-preserving static `href` attributes and `.swe-lang-pill` markup on the
     navbar language switcher (zero layout shift and works even without JavaScript).
  3. Depth-normalized relative paths (`../../docs/...` on `/pages/*.html`) for shared
     manuscript PDFs and the Portuguese seminar presentation in navbar/footer links.
"""

import re
import sys
from pathlib import Path

BASE_URL = "https://ederson-passos.github.io/applied-numerical-methods"


def build_pill_html(current_lang: str) -> str:
    en_cls = "swe-lang-opt is-current" if current_lang == "en" else "swe-lang-opt"
    pt_cls = "swe-lang-opt is-current" if current_lang == "pt-BR" else "swe-lang-opt"
    return (
        f'<span class="{en_cls}">EN</span>'
        f'<span class="swe-lang-sep">|</span>'
        f'<span class="{pt_cls}">PT-BR</span>'
    )


def process_html_file(site_dir: Path, lang: str, html_path: Path) -> None:
    rel_inside_lang = html_path.relative_to(site_dir / lang).as_posix()
    in_pages_subdir = rel_inside_lang.startswith("pages/")
    target_lang = "pt-BR" if lang == "en" else "en"

    url_tail = "" if rel_inside_lang == "index.html" else rel_inside_lang
    en_url = f"{BASE_URL}/en/{url_tail}"
    pt_url = f"{BASE_URL}/pt-BR/{url_tail}"
    canonical_url = en_url if lang == "en" else pt_url
    x_default_url = f"{BASE_URL}/"

    if in_pages_subdir:
        switched_rel_href = f"../../{target_lang}/{rel_inside_lang}"
    else:
        switched_rel_href = f"../{target_lang}/"

    html = html_path.read_text(encoding="utf-8")

    # 1. Inject hreflang (and canonical if absent) before </head>
    seo_tags = []
    if 'rel="canonical"' not in html:
        seo_tags.append(f'  <link rel="canonical" href="{canonical_url}">')
    if 'hreflang="en"' not in html:
        seo_tags.append(f'  <link rel="alternate" hreflang="en" href="{en_url}">')
    if 'hreflang="pt-BR"' not in html:
        seo_tags.append(f'  <link rel="alternate" hreflang="pt-BR" href="{pt_url}">')
    if 'hreflang="x-default"' not in html:
        seo_tags.append(f'  <link rel="alternate" hreflang="x-default" href="{x_default_url}">')

    if seo_tags and "</head>" in html:
        html = html.replace("</head>", "\n".join(seo_tags) + "\n</head>", 1)

    # 2. Upgrade navbar language switcher link statically (exact subpage href + pill markup)
    pill_inner = build_pill_html(lang)

    def _replace_lang_anchor(match: re.Match) -> str:
        open_tag = match.group(1)
        # Update href attribute
        open_tag = re.sub(r'href="[^"]*"', f'href="{switched_rel_href}"', open_tag)
        # Add swe-lang-pill class if nav-link
        if 'class="' in open_tag and "swe-lang-pill" not in open_tag:
            open_tag = re.sub(r'class="([^"]*)"', r'class="\1 swe-lang-pill"', open_tag)
        return f"{open_tag}{pill_inner}</a>"

    html = re.sub(
        r'(<a\b[^>]*(?:aria-label="(?:Switch language|Alternar idioma)[^"]*")[^>]*>)(.*?)(</a>)',
        _replace_lang_anchor,
        html,
        flags=re.DOTALL,
    )

    # 3. Fix shared ../docs/ links on /pages/*.html if Quarto left single ../docs/
    if in_pages_subdir:
        html = re.sub(
            r'href="\.\./docs/(computational_work|manuscript)/',
            r'href="../../docs/\1/',
            html,
        )

    html_path.write_text(html, encoding="utf-8")


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    site_dir = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else (root / "_site")
    if not site_dir.exists():
        raise SystemExit(f"Site directory not found: {site_dir}")

    processed = 0
    for lang in ("en", "pt-BR"):
        lang_dir = site_dir / lang
        if not lang_dir.exists():
            raise SystemExit(f"Missing rendered language directory: {lang_dir}")
        for html_file in sorted(lang_dir.rglob("*.html")):
            if "site_libs" in html_file.parts:
                continue
            process_html_file(site_dir, lang, html_file)
            processed += 1

    print(f"POSTPROCESS SEO & NAV OK: {processed} HTML pages updated across en and pt-BR.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
