#!/usr/bin/env python
"""Reproduce the TabAdapter results of Table 1 on the benchmark datasets.

For every dataset the test accuracy of TabICL v2 is reported for

* the tabular features only,
* tabular features + TabAdapter columns (inductive protocol, and optionally the
  batch-standardization protocol used in the paper),
* tabular features + standardized PCA scores (training-free baseline),
* tabular features + the raw embeddings.

Usage::

    python reproduce/run_benchmark.py --data-dir data/cache
    python reproduce/run_benchmark.py --data-dir data/cache --seeds 42 43 44 45 46
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from common import (BENCHMARK, PAPER_RESULTS, benchmark_embeddings, format_mean_std, load_cache, pca_columns,
                    select_datasets, tabicl_accuracy)
from tabadapter import TabAdapter, __version__


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="directory with <key>_precomputed.pt files")
    parser.add_argument("--datasets", nargs="*", default=None, help="subset of: " + ", ".join(d.key for d in BENCHMARK))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="seeds for training TabAdapter")
    parser.add_argument("--protocols", nargs="+", default=["inductive", "paper"], choices=["inductive", "paper"],
                        help="how TabAdapter columns are standardized at inference time")
    parser.add_argument("--fusion", default="sum_normalize", choices=["sum_normalize", "concat"],
                        help="how image and text embeddings of PetFinder are combined")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--tabicl-ckpt", type=Path, default=None,
                        help="path to the TabICL v2 checkpoint (downloaded from the Hugging Face Hub when omitted)")
    parser.add_argument("--tabicl-kv-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="let TabICL reuse the computations of the training set (default: on; much faster on the larger "
                             "data sets, same predictions up to floating-point noise)")
    parser.add_argument("--skip-baselines", action="store_true", help="only run TabICL-only and TabAdapter")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "benchmark.json")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def run_dataset(dataset, args: argparse.Namespace) -> Dict:
    cache = load_cache(args.data_dir / f"{dataset.key}_precomputed.pt")
    embeddings = benchmark_embeddings(cache, dataset.modalities, args.fusion)
    x_tab, y = cache["x_tab"], cache["y"]
    train_idx, test_idx = cache["train_idx"], cache["test_idx"]
    entry: Dict = {
        "n_rows": int(len(y)), "n_features": int(x_tab.shape[1]), "embedding_dim": int(embeddings.shape[1]),
        "n_classes": int(len(np.unique(y))), "paper": PAPER_RESULTS.get(dataset.name, {}),
    }

    def evaluate(extra: Optional[np.ndarray]) -> float:
        table = x_tab if extra is None else np.hstack([x_tab, extra])
        return tabicl_accuracy(table, y, train_idx, test_idx, args.device, args.tabicl_ckpt, args.tabicl_kv_cache)

    entry["tabicl_only"] = evaluate(None)
    entry["tabadapter"] = {protocol: [] for protocol in args.protocols}
    for seed in args.seeds:
        started = time.perf_counter()
        adapter = TabAdapter(seed=seed, device=args.device, verbose=args.verbose).fit(embeddings[train_idx])
        if "n_columns" not in entry:
            entry["n_columns"] = int(adapter.n_columns_)
            entry["n_parameters"] = int(adapter.n_parameters_)
            entry["train_seconds"] = round(time.perf_counter() - started, 2)
        for protocol in args.protocols:
            entry["tabadapter"][protocol].append(evaluate(adapter.transform(embeddings, protocol=protocol)))
    if not args.skip_baselines:
        entry["pca"] = evaluate(pca_columns(embeddings[train_idx], embeddings, entry["n_columns"]))
        entry["raw_embeddings"] = evaluate(embeddings)
    return entry


def render_table(results: Dict, args: argparse.Namespace) -> str:
    columns: List = [("tabicl_only", "TabICL only"), ("inductive", "+ TabAdapter")]
    if "paper" in args.protocols:
        columns.append(("paper", "+ TabAdapter (paper protocol)"))
    if not args.skip_baselines:
        columns += [("pca", "+ PCA scores"), ("raw_embeddings", "+ raw embeddings")]

    def cell(entry: Dict, key: str) -> str:
        value = entry["tabadapter"][key] if key in ("inductive", "paper") else [entry[key]]
        text = format_mean_std(value)
        reference = entry["paper"].get({"inductive": "tabadapter"}.get(key, key))
        return "%s (paper %s)" % (text, "%.4f" % reference) if reference is not None else text

    def values_of(entry: Dict, key: str) -> List[float]:
        return entry["tabadapter"][key] if key in ("inductive", "paper") else [entry[key]]

    header = ["Dataset"] + [title for _, title in columns] + ["K", "Params", "Train s"]
    rows = []
    for name, entry in results.items():
        rows.append([name] + [cell(entry, key) for key, _ in columns]
                    + [str(entry["n_columns"]), str(entry["n_parameters"]), "%.1f" % entry["train_seconds"]])
    average = ["Average"]
    for key, _ in columns:
        average.append(format_mean_std([np.mean(values_of(entry, key)) for entry in results.values()]))
    rows.append(average + ["", "", "%.1f" % np.mean([e["train_seconds"] for e in results.values()])])
    widths = [max(len(str(row[i])) for row in [header] + rows) for i in range(len(header))]
    lines = ["| " + " | ".join(str(h).ljust(w) for h, w in zip(header, widths)) + " |",
             "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(v).ljust(w) for v, w in zip(row, widths)) + " |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    results: Dict = {}
    for dataset in select_datasets(args.datasets):
        print("== %s" % dataset.name, flush=True)
        started = time.perf_counter()
        results[dataset.name] = run_dataset(dataset, args)
        entry = results[dataset.name]
        entry["total_seconds"] = round(time.perf_counter() - started, 1)
        print("   K=%d, %d parameters, training %.1fs, total %.1fs" % (
            entry["n_columns"], entry["n_parameters"], entry["train_seconds"], entry["total_seconds"]))
        for key in ("tabicl_only", "pca", "raw_embeddings"):
            if key in entry:
                print("   %-24s %.4f" % (key, entry[key]))
        for protocol, values in entry["tabadapter"].items():
            print("   %-24s %s" % ("tabadapter/" + protocol, format_mean_std(values)))
        sys.stdout.flush()

    print("\n" + render_table(results, args))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "tabadapter_version": __version__,
        "settings": {"seeds": args.seeds, "protocols": args.protocols, "fusion": args.fusion, "device": args.device,
                     "tabicl_checkpoint": str(args.tabicl_ckpt) if args.tabicl_ckpt else None,
                     "tabicl_kv_cache": args.tabicl_kv_cache},
        "datasets": results,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nSaved %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
