"""Score-level checks for CellAudit (standard library only).

Call with python -m cellaudit.revision from the checkout. The bundled data
start at reported summaries. Functions taking raw scores are separate.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from .paths import project_path

ROOT = project_path("revision/norman_reported.csv").parent
SCALES = (0, 0.5, 1, 1.5, 2)


def finite(values, n=None):
    xs = list(map(float, values))
    if not xs or (n is not None and len(xs) != n) or not all(map(math.isfinite, xs)):
        raise ValueError("Expected finite scores of the specified length")
    return xs


def quantile(xs, p):
    if not 0 <= p <= 1:
        raise ValueError("Invalid probability")
    xs = sorted(finite(xs))
    i, w = divmod((len(xs) - 1) * p, 1)
    i = int(i)
    return (1-w)*xs[i] + w*xs[min(i+1, len(xs)-1)]


def classify(low, high, threshold):
    low, high, threshold = finite([low, high, threshold])
    if low > high or threshold < 0:
        raise ValueError("Invalid bounds or threshold")
    if low > threshold:
        return "claim_supported"
    if high <= threshold:
        return "behaviorally_unsupported"
    return "inconclusive"


def replacement(drop, reference):
    """32 paired drops and explicitly supplied reference scores for one fit."""
    drop, reference = finite(drop, 32), finite(reference, 32)
    tau = quantile([abs(a-b) for a, b in combinations(reference, 2)], .95)
    lo, hi = quantile(drop, .025), quantile(drop, .975)
    return dict(mean=mean(drop), lower=lo, upper=hi, threshold=tau,
                status=classify(lo, hi, tau))


def decomposition(u11, u01, u10, u00, control):
    """First index is fingerprint correctness. Second index is dose correctness."""
    a, b, c, d, e = finite([u11, u01, u10, u00, control])
    return dict(structure=((a-b)+(c-d))/2, dose=((a-c)+(b-d))/2,
                interaction=a-b-c+d, residual=d-e, full=a-e)


def norman(mse, replaced):
    mse = finite([mse])[0]
    ys = finite(replaced, 32)
    if min([mse]+ys) < 0:
        raise ValueError("MSE must be nonnegative")
    g = [y-mse for y in ys]
    ratio, low = mean(g)/max(mse, 1e-12), quantile(g, .05)
    return dict(relative_increase=ratio, q05=low, passes=ratio > .001 and low > 0)


def rows(folder, name):
    with (folder/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def study(folder=ROOT):
    groups, values = defaultdict(list), defaultdict(dict)
    for r in rows(folder, "effect_threshold_stability_source.csv"):
        k = (r["cohort"], r["fold"], r["input"])
        lo, hi, t, effect, margin = finite(r[x] for x in
            ("lower_effect", "upper_effect", "threshold", "mean_effect", "qualification_margin"))
        if classify(lo, hi, t) != r["status"] or abs(lo-t-margin) > 1e-10:
            raise ValueError("Inconsistent recorded decision or margin")
        groups[k].append((r["audit_unit_id"], lo, t, effect))
    expected = {(c, f, x) for c in ("LINCS-Pilot1", "LKCP Batch 2")
                for f in ("4", "5") for x in ("Chemical identity", "Dose")}
    if set(groups) != expected:
        raise ValueError("Incomplete chemical panel")
    panel = []
    for k, g in sorted(groups.items()):
        if len(g) != 50 or len({v[0] for v in g}) != 50:
            raise ValueError("Expected 50 distinct fit identifiers per panel")
        panel.append(dict(dataset=k[0], fold=k[1], input=k[2], n=len(g),
                          mean_drop=mean(x[3] for x in g), mean_lower=mean(x[1] for x in g),
                          mean_threshold=mean(x[2] for x in g), mean_margin=mean(x[1]-x[2] for x in g),
                          counts=[sum(lo > s*t for _,lo,t,_ in g) for s in SCALES]))
    for r in rows(folder, "chemical_dose_decomposition_source.csv"):
        if r["metric"] != "global_pcc":
            continue
        v = values[r["cohort"],r["fold"]]
        m, sd, lo, hi = finite(r[x] for x in ("mean","std","ci95_low","ci95_high"))
        half = 2.262157163*sd/math.sqrt(10)
        if int(r["n"]) != 10 or sd < 0 or max(abs(lo-m+half),abs(hi-m-half)) > 1e-8:
            raise ValueError("Interval inconsistent with ten search summaries")
        if r["component"] in v:
            raise ValueError("Duplicate component")
        v[r["component"]] = [m,lo,hi]
    if set(values) != {k[:2] for k in expected}:
        raise ValueError("Missing decomposition panel")
    for v in values.values():
        if len(v)!=6 or "chemical_dose_interaction" not in v or "decomposition_residual" not in v:
            raise ValueError("Incomplete decomposition")
        if abs(sum(v[x][0] for x in ("chemical_shapley","dose_shapley",
                   "double_shuffled_over_anchor"))-v["full_over_anchor"][0]) > 1e-7:
            raise ValueError("Decomposition does not close")
    pairs = rows(folder, "norman_reported.csv")
    panels = {f: {row["model"] for row in pairs if row["fold"] == f} for f in ("4", "5")}
    if (len(pairs) != 14 or len(panels["4"]) != 7 or panels["4"] != panels["5"]
            or not {"h0", "GEARS", "Additive singles"} <= panels["4"]):
        raise ValueError("Expected the same seven predictors in both Norman evaluations")
    starts = {r["fold"]:finite([r["pcc"]])[0] for r in pairs if r["model"]=="h0"}
    for r in pairs:
        p, drop = finite([r["pcc"],r["drop"]])
        if abs(p)>1 or abs(p-drop)>1:
            raise ValueError("Impossible PCC")
        r["difference_from_h0_rounded"] = round(p-starts[r["fold"]],4)
    return dict(scales=SCALES, chemical=panel, decomposition={
        "/".join(k):v for k,v in values.items()}, norman_reported=pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, help="JSON object with kind and function inputs")
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.scores:
        x = json.loads(args.scores.read_text(encoding="utf-8"))
        result = dict(replacement=replacement, decomposition=decomposition,
                      norman=norman)[x.pop("kind")](**x)
    else:
        result = study(args.folder)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
