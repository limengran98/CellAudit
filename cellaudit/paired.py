"""Compare two fixed checkpoints under identical compound replacements."""
from __future__ import annotations

import json
from pathlib import Path

from cellscientist.inference import compound_analysis, load_arrays, load_predictor


def paired_audit(before, after, arrays, *, maps=32, seed=41):
    """Keep the response rows and donor assignments identical across models."""
    if seed is None:
        raise ValueError("A fixed replacement seed is required")
    first, second = (
        compound_analysis(model, tensors, arrays, maps=maps, seed=seed)
        for model, tensors in (before, after)
    )
    if first["replacement_sha256"] != second["replacement_sha256"]:
        raise ValueError("The two models were evaluated with different replacements")
    delta = None
    if first["matched_samples"]:
        delta = second["compound_mse_increase"] - first["compound_mse_increase"]
    return {
        "before": first,
        "after": second,
        "change_in_compound_contribution": delta,
        "change_in_full_sample_mse": second["prediction"]["mse"] - first["prediction"]["mse"],
    }


def compare_files(args):
    arrays = load_arrays(args.data, target=True)
    result = paired_audit(
        load_predictor(args.source, args.before, args.normalizer),
        load_predictor(args.source, args.after, args.normalizer),
        arrays, maps=args.maps, seed=args.seed,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result
