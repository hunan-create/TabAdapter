#!/usr/bin/env python
"""Reproduce the component ablation (Table 2 of the paper).

Every variant trains TabAdapter with one component removed or changed and
reports the test accuracy of TabICL on tabular features + adapter columns.

Usage::

    python reproduce/run_ablation.py --data-dir data/cache
    python reproduce/run_ablation.py --data-dir data/cache --variants full no_pca_init --datasets cloth
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from common import benchmark_embeddings, format_mean_std, load_cache, select_datasets, tabicl_accuracy
from tabadapter import TabAdapter, __version__

#: variant name -> keyword arguments of TabAdapter
ABLATIONS: Dict[str, Dict[str, Any]] = {
    "full": {},
    "no_pca_init": {"pca_init": False},                     # column heads keep their random initialization
    "no_decorrelation": {"decorrelation_weight": 0.0},       # reconstruction loss only
    "narrow_torso": {"hidden_sizes": [256, 64]},             # 64-d instead of 128-d bottleneck
    "fixed_columns": {"columns": 50},                        # no PCA-based column count
}

#: Test accuracy reported in the paper (Table 2).
PAPER_ABLATION: Dict[str, Dict[str, float]] = {
    "full": {"Cloth": 0.6209, "Airbnb": 0.3937, "Salary": 0.4642, "CBIS-DDSM": 0.8566, "PetFinder": 0.4253},
    "no_pca_init": {"Cloth": 0.6127, "Airbnb": 0.3907, "Salary": 0.4629, "CBIS-DDSM": 0.8566, "PetFinder": 0.4310},
    "no_decorrelation": {"Cloth": 0.6135, "Airbnb": 0.3852, "Salary": 0.4636, "CBIS-DDSM": 0.8566, "PetFinder": 0.4350},
    "narrow_torso": {"Cloth": 0.6004, "Airbnb": 0.3900, "Salary": 0.4626, "CBIS-DDSM": 0.8566, "PetFinder": 0.4390},
    "fixed_columns": {"Cloth": 0.5959, "Airbnb": 0.3814, "Salary": 0.4585, "CBIS-DDSM": 0.8566, "PetFinder": 0.4337},
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with <key>_precomputed.pt files")
    parser.add_argument("--datasets", nargs="*", default=None, help="subset of: cloth, airbnb, salary, cbis_ddsm, petfinder")
    parser.add_argument("--variants", nargs="+", default=list(ABLATIONS), choices=list(ABLATIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--fusion", default="sum_normalize", choices=["sum_normalize", "concat"])
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--tabicl-ckpt", type=Path, default=None)
    parser.add_argument("--tabicl-kv-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="let TabICL reuse the computations of the training set (default: on; much faster on the larger "
                             "data sets, same predictions up to floating-point noise)")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "ablation.json")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = select_datasets(args.datasets)
    caches = {dataset.key: load_cache(args.data_dir / f"{dataset.key}_precomputed.pt") for dataset in datasets}
    results: Dict[str, Dict[str, Dict[str, Any]]] = {variant: {} for variant in args.variants}

    for variant in args.variants:
        for dataset in datasets:
            cache = caches[dataset.key]
            embeddings = benchmark_embeddings(cache, dataset.modalities, args.fusion)
            x_tab, y = cache["x_tab"], cache["y"]
            train_idx, test_idx = cache["train_idx"], cache["test_idx"]
            accuracies: List[float] = []
            started = time.perf_counter()
            for seed in args.seeds:
                adapter = TabAdapter(seed=seed, device=args.device, **ABLATIONS[variant]).fit(embeddings[train_idx])
                table = np.hstack([x_tab, adapter.transform(embeddings)])
                accuracies.append(tabicl_accuracy(table, y, train_idx, test_idx, args.device, args.tabicl_ckpt, args.tabicl_kv_cache))
            results[variant][dataset.name] = {
                "accuracy": accuracies, "n_columns": int(adapter.n_columns_), "n_parameters": int(adapter.n_parameters_),
                "train_seconds": round((time.perf_counter() - started) / len(args.seeds), 2),
            }
            print("%-14s %-10s %s (paper %s)  K=%d  %.0fs" % (
                variant, dataset.name, format_mean_std(accuracies),
                PAPER_ABLATION[variant].get(dataset.name, "-"), adapter.n_columns_,
                time.perf_counter() - started), flush=True)

    names = [dataset.name for dataset in datasets]
    header = ["Variant"] + names + ["Mean", "Diff vs full"]
    rows = []
    for variant in args.variants:
        means = [np.mean(results[variant][name]["accuracy"]) for name in names]
        reference = [np.mean(results["full"][name]["accuracy"]) for name in names] if "full" in results else means
        rows.append([variant] + ["%.4f" % value for value in means] + ["%.4f" % np.mean(means), "%+.4f" % (np.mean(means) - np.mean(reference))])
    widths = [max(len(str(row[index])) for row in [header] + rows) for index in range(len(header))]
    lines = ["| " + " | ".join(str(value).ljust(width) for value, width in zip(header, widths)) + " |",
             "|" + "|".join("-" * (width + 2) for width in widths) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(value).ljust(width) for value, width in zip(row, widths)) + " |")
    print("\n" + "\n".join(lines))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "tabadapter_version": __version__,
        "settings": {"seeds": args.seeds, "fusion": args.fusion, "device": args.device,
                     "tabicl_checkpoint": str(args.tabicl_ckpt) if args.tabicl_ckpt else None,
                     "tabicl_kv_cache": args.tabicl_kv_cache, "variants": {variant: ABLATIONS[variant] for variant in args.variants}},
        "results": results,
    }, indent=2), encoding="utf-8")
    print("\nSaved %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
