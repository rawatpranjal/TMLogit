"""Run six recovery studies and two comparisons on synthetic choice panels."""

import csv
import json
import platform
import tempfile
from pathlib import Path
from time import process_time

import matplotlib
import numpy as np
import scipy
import torch

import diagrams
import nest_evaluation
import nest_simulation
from attention import inspect_attention
from checks import checks, specification
from comparison import compare
from estimation import fit, predict
from figures import COLUMNS, plot_histories, plot_recovery, recovery_points
from likelihood import PanelLogit
from nest_checks import check_models
from recovery import evaluate
from shoppers import example
from simulation import COMMON_SEED, SEED, common_sample, generate
from tables import (
    ROOT,
    comparison_table,
    logit_table,
    recovery_table,
    shopper_table,
    substitution_table,
)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def recovery_study(models, out):
    fits, errors, table = {}, {}, {}
    for model in models:
        family = model.family
        train, _ = generate(family, "train")
        errors[family] = specification(model, train)
        fits[family] = fit(model, train)
    write_json(out / "specification.json", errors)
    points = {}
    for family, (net, early) in fits.items():
        x, draws = generate(family, "holdout")
        predictions = predict(net, x, early)
        evaluate(family, x, draws, predictions, table)
        points[family] = recovery_points(family, x, draws, predictions)
    plot_recovery(points, out)
    if "mixture" in points:
        diagrams.recovery(points["mixture"]["utility"], out)
    for group, rows in table.items():
        write_csv(out / f"{group}.csv", rows)
    failed = [r for r in table["flags"] if not r["passed"]]
    print(f"{len(table['flags'])} recovery targets, {len(failed)} flagged", failed)
    return recovery_table(out)


def logit_study(models, out, comparison):
    results, points = {}, {}
    for model in models:
        family = model.family
        net, _ = fit(model, nest_simulation.generate(family, "train"))
        x = nest_simulation.generate(family, "holdout")
        prediction = nest_evaluation.predict(net, x)
        results[family], points[family] = nest_evaluation.recovery(net, x, prediction)
        if family == "cross":
            cross_fit = net, prediction
            cross_holdout = x
        print(f"{family} recovery checks: {results[family]['passed']}", flush=True)
    write_json(out / "logit_recovery.json", results)
    plot_recovery(points, out, {"logit_utility": COLUMNS["utility"]})
    tables = [logit_table(out)]
    if comparison:
        train = nest_simulation.generate("cross", "train")
        fits = {}
        for model in models:
            if model.family == "cross":
                fits["cross"] = cross_fit
            else:
                net, _ = fit(model, train)
                fits[model.family] = net, nest_evaluation.predict(net, cross_holdout)
        responses, rows = nest_evaluation.substitution(cross_holdout, fits)
        write_json(out / "substitution.json", responses)
        plot_recovery(
            rows, out, {"substitution": ("Own", "Same brand", "Same style", "Neither")}
        )
        tables.append(substitution_table(out))
    return tables


def comparison_study(models, logits, out):
    train, _, _ = common_sample("train")
    x, bits, beta = common_sample("holdout")
    scores = {}
    for model in logits:
        net, _ = fit(model, train, comparison=True)
        _, _, loss = nest_evaluation.predict(net, x)
        scores[model.family] = nest_evaluation.scores(loss)
    write_json(out / "logit_comparison.json", scores)
    fits = {model.family: fit(model, train, comparison=True)[0] for model in models}
    predictions = {family: predict(net, x) for family, net in fits.items()}
    shoppers = example(x, predictions)
    write_json(out / "shoppers.json", shoppers)
    plot_histories(shoppers["history"], out)
    report = inspect_attention(fits["mixture"], x, predictions["mixture"], shoppers)
    write_json(out / "attention.json", report)
    diagrams.attention(report, out)
    diagrams.architecture(out)
    results, audits, cells = compare(x, bits, beta, predictions)
    write_json(out / "comparison.json", results)
    write_json(out / "audit.json", audits)
    fields = [
        "family",
        "A",
        "B",
        "people",
        "mean1",
        "mean2",
        "var1",
        "var2",
        "cov",
        "rho",
        "price",
    ]
    write_csv(
        out / "comparison_cells.csv",
        [dict(zip(fields, row, strict=True)) for row in cells],
    )
    for name, row in results.items():
        if "grid" in row:
            grid = row["grid"]
            if grid["final_nll_delta"] > 5e-5 or grid["price_max_delta"] > 5e-4:
                print(f"Integration warning for {name}: {grid}")
    return comparison_table(out)


def run(models, *, comparison):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = ROOT / "runs" / ("full" if comparison else models[0].family)
    try:
        out.mkdir(parents=True)
    except FileExistsError:
        out = Path(tempfile.mkdtemp(prefix=out.name + "-", dir=out.parent))
    print(f"Writing results to {out}", flush=True)
    write_json(
        out / "recipe.json",
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            matplotlib=matplotlib.__version__,
            torch=torch.__version__,
            recovery_seed=SEED,
            comparison_seed=COMMON_SEED if comparison else None,
            models=[m.family for m in models],
            threads=torch.get_num_threads(),
        ),
    )
    mixed = [m for m in models if issubclass(m, PanelLogit)]
    logits = [m for m in models if not issubclass(m, PanelLogit)]
    if logits:
        write_json(out / "nest_checks.json", check_models(logits))
    if mixed:
        write_json(out / "checks.json", checks(mixed))
    print("Likelihood and gradient checks passed.", flush=True)
    tables = logit_study(logits, out, comparison) if logits else []
    if mixed:
        tables.append(recovery_study(mixed, out))
    if comparison:
        tables.append(comparison_study(mixed, logits, out))
        tables.append(shopper_table(out))
    report = "\n\n".join(tables) + "\n"
    (out / "tables.md").write_text(report)
    print(report)
    print(f"Results in {out} ({process_time():.1f} CPU seconds)")


def recover(model):
    run([model], comparison=False)


if __name__ == "__main__":
    from cross_nested_logit import CrossNestedLogit
    from latent_class import LatentClass
    from logit import Logit
    from mixture import Mixture
    from nested_logit import NestedLogit
    from normal import Normal

    run(
        [Logit, NestedLogit, CrossNestedLogit, Normal, LatentClass, Mixture],
        comparison=True,
    )
