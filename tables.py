"""Check the overview and study tables using only the standard library."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGITS = {"logit": "Logit", "nested": "Nested logit", "cross": "Cross-nested logit"}
NAMES = {
    **LOGITS,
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


def logit_table(root):
    recovery = json.loads((root / "logit_recovery.json").read_text())
    rows = []
    for family, row in recovery.items():
        p = row["parameters"]
        shared = [
            f"{p[k]['fit']:.4f}" if k in p else "n/a"
            for k in ("price", "lambda", "alpha")
        ]
        errors = [
            *row["slope_rmse"],
            *(row["utility_rmse"][k] for k in ("price", "x1", "x2", "total")),
        ]
        rows.append([NAMES[family], *shared, *(f"{v:.4f}" for v in errors)])
    return markdown(
        [
            "Model",
            "Price slope",
            "λ",
            "α",
            "β₁",
            "β₂",
            "Price term",
            "Attribute 1",
            "Attribute 2",
            "Total",
        ],
        rows,
    )


def substitution_table(root):
    results = json.loads((root / "substitution.json").read_text())
    rows = []
    for family, row in results.items():
        errors = [
            row["changes"][k]["rmse"] if "changes" in row else 0.0
            for k in ("own", "brand", "style", "neither")
        ]
        rows.append([NAMES[family], f"{row['nll']:.6f}", *(f"{v:.5f}" for v in errors)])
    return markdown(
        ["Model", "NLL", "Own", "Same brand", "Same style", "Neither"], rows
    )


def choice_shares(row):
    best = max(row["p"])
    return [f"**{v:.1%}**" if v == best else f"{v:.1%}" for v in row["p"]]


def format_shoppers(example):
    rows = []
    for family, pair in example["models"].items():
        for i, row in enumerate(pair, 1):
            means = [f"{b:.2f}" for b in row["mean"]]
            rows.append([NAMES[family], str(i), *means, *choice_shares(row)])
    return markdown(
        ["Model", "Shopper", "Mean β₁", "Mean β₂", "A1", "A2", "B1", "B2"], rows
    )


def shopper_table(root):
    return format_shoppers(json.loads((root / "shoppers.json").read_text()))


def format_example(data, report):
    a, b = report["target_events"]
    rows = []
    for i, row in enumerate(data["models"]["mixture"]):
        values = data["history"]["values"][i]
        weights = " / ".join(f"{w:.1%}" for w in row["fit"]["weight"])
        rows.append(
            [
                str(i + 1),
                f"{values[a - 1]}, {values[b - 1]}",
                weights,
                *choice_shares(row),
            ]
        )
    return markdown(
        ["Shopper", f"Values at {a}, {b}", "Mixture weights", "A1", "A2", "B1", "B2"],
        rows,
    )


def example_table(root):
    data = json.loads((root / "shoppers.json").read_text())
    report = json.loads((root / "attention.json").read_text())
    return format_example(data, report)


def comparison_table(root):
    results = json.loads((root / "comparison.json").read_text())
    results.update(json.loads((root / "logit_comparison.json").read_text()))
    audit = json.loads((root / "audit.json").read_text())
    rows = []
    for family, name in NAMES.items():
        s = results[family]
        values = [
            s["nll"],
            audit[family]["nll"] if family in audit else None,
            s["first"],
            s["fourth_prior"],
            s["fourth_post"],
        ]
        rows.append([name, *(f"{v:.6f}" if v is not None else "n/a" for v in values)])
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
    """Pr Sigma alpha bar begin beta ell end eta exp frac gamma in lambda lbrace ldots
    left log mathcal mathrm mid mu pi prod qquad quad rbrace rho right sim sqrt
    sum text top underbrace varepsilon xi""".split()
)


def lint_math(readme, filename="README.md"):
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
            errors.append(f"{filename}:{line}: {hint}")
    if errors:
        raise SystemExit("\n".join(errors))


def check_readme(root):
    readme = (ROOT / "README.md").read_text()
    study = (ROOT / "study.md").read_text()
    lint_math(readme)
    lint_math(study, "study.md")
    if example_table(root) not in readme:
        raise SystemExit(f"README.md differs from {root}:\n{example_table(root)}")
    for name in ("architecture", "recovery", "attention"):
        image = f"{name}.png"
        if f"(results/{image})" not in readme or not (root / image).is_file():
            raise SystemExit(f"Missing {image} in README.md or {root}")
    for render in (
        logit_table,
        recovery_table,
        substitution_table,
        comparison_table,
        shopper_table,
    ):
        table = render(root)
        if table not in study:
            raise SystemExit(f"study.md differs from {root}:\n{table}")
    print(
        f"All six tables match the overview and study at displayed precision ({root})."
    )


if __name__ == "__main__":
    import sys

    check_readme(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
