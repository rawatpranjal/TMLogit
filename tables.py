"""Render the tables and check the README using only the standard library."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = {
    "normal": "Correlated normal",
    "class": "Two latent classes",
    "mixture": "Two normal components",
    "matched": "Known moments, normal shape",
    "truth": "Known distribution",
}


def markdown(headers, rows):
    def line(values):
        return "| " + " | ".join(values) + " |"

    return "\n".join(
        [
            line(headers),
            line(["---"] + ["---:"] * (len(headers) - 1)),
            *(line(row) for row in rows),
        ]
    )


def recovery_table(root):
    with (root / "parameters.csv").open() as stream:
        params = [r for r in csv.DictReader(stream) if r["epoch"] == "28"]
    with (root / "utility.csv").open() as stream:
        terms = {
            (r["family"], r["target"], r["term"]): float(r["rmse"])
            for r in csv.DictReader(stream)
            if r["epoch"] == "28"
        }

    rows = []
    for family in dict.fromkeys(r["family"] for r in params):
        p = {r["term"]: r for r in params if r["family"] == family}
        values = [
            float(p["price"]["fit_mean"]),
            max(float(p[t]["rmse"]) for t in ("mean1", "mean2")),
            max(float(p[t]["rmse"]) for t in ("var1", "var2")),
            *(terms[family, "expected", t] for t in ("price", "x1", "x2", "total")),
            terms[family, "fixed_draw", "total"],
        ]
        rows.append([NAMES[family], *(f"{v:.4f}" for v in values)])
    return markdown(
        [
            "Model",
            "Price slope",
            "Mean",
            "Variance",
            "Price term",
            "Attribute 1",
            "Attribute 2",
            "Total",
            "Fixed draw",
        ],
        rows,
    )


def comparison_table(root):
    results = json.loads((root / "comparison.json").read_text())
    audit = json.loads((root / "audit.json").read_text())
    rows = []
    for family, name in NAMES.items():
        s = results[family]
        values = [
            s["nll"],
            audit[family]["nll"],
            s["first"],
            s["fourth_prior"],
            s["fourth_post"],
        ]
        rows.append([name, *(f"{v:.6f}" for v in values)])
    return markdown(
        [
            "Model",
            "Panel (41)",
            "Panel (81)",
            "Choice 1",
            "Choice 4, prior",
            "Choice 4, updated",
        ],
        rows,
    )


# These commands rendered as MathML on the public GitHub page. Check new
# commands in a browser before adding them. The Markdown API alone can miss errors.
VERIFIED_MACROS = set(
    """Pr Sigma bar begin beta ell end eta exp frac gamma in lambda lbrace ldots
    left log mathcal mathrm mid mu pi prod qquad quad rbrace rho right sim sqrt
    sum text top underbrace varepsilon xi""".split()
)


def lint_math(readme):
    errors = []
    for expr in re.finditer(r"\$\$.*?\$\$|\$[^$\n]+\$|```math\n.*?```", readme, re.S):
        for macro in re.finditer(r"\\([A-Za-z]+)", expr.group()):
            if macro[1] in VERIFIED_MACROS:
                continue
            line = readme.count("\n", 0, expr.start() + macro.start()) + 1
            hint = (
                r"GitHub rejects \operatorname. Use \mathrm instead."
                if macro[1] == "operatorname"
                else f"Verify {macro[0]} in GitHub's math renderer."
            )
            errors.append(f"README.md:{line}: {hint}")
    if errors:
        raise SystemExit("\n".join(errors))


def check_readme(root):
    readme = (ROOT / "README.md").read_text()
    lint_math(readme)
    for table in (recovery_table(root), comparison_table(root)):
        if table not in readme:
            raise SystemExit(f"README differs from {root}:\n{table}")
    print(f"Both tables match the README at displayed precision ({root}).")


if __name__ == "__main__":
    import sys

    check_readme(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
