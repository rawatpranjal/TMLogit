"""Run the three recovery studies and the common-population comparison."""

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

from checks import checks, specification
from comparison import compare
from estimation import fit, predict
from figures import plot_recovery, recovery_points
from recovery import evaluate
from simulation import COMMON_SEED, SEED, common_sample, generate
from tables import ROOT, comparison_table, recovery_table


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
    for group, rows in table.items():
        write_csv(out / f"{group}.csv", rows)
    failed = [r for r in table["flags"] if not r["passed"]]
    print(f"{len(table['flags'])} recovery targets, {len(failed)} flagged", failed)
    return recovery_table(out)


def comparison_study(models, out):
    train, _, _ = common_sample("train")
    fits = {model.family: fit(model, train, comparison=True)[0] for model in models}
    x, bits, beta = common_sample("holdout")
    predictions = {family: predict(net, x) for family, net in fits.items()}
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
    write_json(out / "checks.json", checks(models))
    print("Likelihood and gradient checks passed.", flush=True)
    tables = [recovery_study(models, out)]
    if comparison:
        tables.append(comparison_study(models, out))
    report = "\n\n".join(tables) + "\n"
    (out / "tables.md").write_text(report)
    print(report)
    print(f"Results in {out} ({process_time():.1f} CPU seconds)")


def recover(model):
    run([model], comparison=False)


if __name__ == "__main__":
    from latent_class import LatentClass
    from mixture import Mixture
    from normal import Normal

    run([Normal, LatentClass, Mixture], comparison=True)
