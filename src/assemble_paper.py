"""Assemble main.tex and supplementary.tex from the section files in build_parts/.

The section files are the editable source.  A reference in one document to a
label defined in the other is replaced by the number found in the other
document's .aux file.  Procedure: run this script, build main.tex and
supplementary.tex, run this script again, rebuild both.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "build_parts"

MAIN_ORDER = [
    "00_head.tex",
    "02_related.tex",
    "03_method.tex",
    "04_theory.tex",
    "05_design.tex",
    "06_sim.tex",
    "07_real.tex",
    "08_safeguard.tex",
    "08b_phase.tex",
    "09_end.tex",
    "10_tail.tex",
]
SUPP_ORDER = ["supp_head.tex", "supp_body.tex", "supp_proofs.tex"]


def read(name: str) -> str:
    return (PARTS / name).read_text(encoding="utf-8")


def aux_numbers(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8", errors="ignore")
    return {m.group(1): m.group(2) for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", text)}


def defined_labels(text: str) -> set[str]:
    return set(re.findall(r"\\label\{([^}]+)\}", text))


def resolve_foreign_refs(text: str, own_labels: set[str], foreign: dict[str, str]) -> str:
    def repl(match: re.Match[str]) -> str:
        label = match.group(1)
        if label not in own_labels and label in foreign:
            return foreign[label]
        return match.group(0)

    return re.sub(r"\\ref\{([^}]+)\}", repl, text)


def main() -> None:
    main_text = "\n".join(read(name) for name in MAIN_ORDER)
    supp_text = (
        "\n".join(read(name) for name in SUPP_ORDER)
        + "\n\\renewcommand{\\bibfont}{\\footnotesize}\\setlength{\\bibsep}{1pt}\n\\bibliographystyle{plainnat}\n\\bibliography{references}\n\n\\end{document}\n"
    )
    main_labels, supp_labels = defined_labels(main_text), defined_labels(supp_text)
    main_text = resolve_foreign_refs(main_text, main_labels, aux_numbers(ROOT / "supplementary.aux"))
    supp_text = resolve_foreign_refs(supp_text, supp_labels, aux_numbers(ROOT / "main.aux"))
    (ROOT / "main.tex").write_text(main_text, encoding="utf-8")
    (ROOT / "supplementary.tex").write_text(supp_text, encoding="utf-8")
    print("written main.tex and supplementary.tex")


if __name__ == "__main__":
    main()
