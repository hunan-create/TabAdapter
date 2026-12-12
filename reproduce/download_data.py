#!/usr/bin/env python
"""Download the raw benchmark datasets.

Airbnb (OpenML) and PetFinder (AutoGluon S3 bucket) are downloaded directly.
Cloth, Salary and CBIS-DDSM are hosted on Kaggle, which requires an account:
the script prints the ``kaggle`` command for them (``pip install kaggle``, API
token in ``~/.kaggle/kaggle.json``).

Usage::

    python reproduce/download_data.py --data-dir data
    python reproduce/download_data.py --data-dir data --dataset airbnb petfinder
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence
from urllib.request import urlretrieve

#: OpenML data set 46665 (melbourne_airbnb) is served as a parquet file; it is converted to the CSV the loader expects.
DIRECT_DOWNLOADS: Dict[str, Dict[str, str]] = {
    "airbnb": {"url": "https://data.openml.org/datasets/0004/46665/dataset_46665.pq", "target": "Airbnb/airbnb.csv",
               "size": "~35 MB", "format": "parquet"},
    "petfinder": {"url": "https://automl-mm-bench.s3.amazonaws.com/petfinder_kaggle.zip", "target": "PetFinder",
                  "size": "~2 GB", "format": "zip"},
}
KAGGLE_COMMANDS: Dict[str, str] = {
    "cloth": "kaggle datasets download -d nicapotato/womens-ecommerce-clothing-reviews -p <data-dir>/Cloth --unzip",
    "salary": "kaggle datasets download -d ankitkalauni/predict-the-data-scientists-salary-in-india -p <data-dir>/Salary --unzip",
    "cbis_ddsm": "kaggle datasets download -d awsaf49/cbis-ddsm-breast-cancer-image-dataset -p <data-dir>/CBIS-DDSM --unzip",
}
NAMES = {"cloth": "Cloth", "airbnb": "Airbnb", "salary": "Salary", "cbis_ddsm": "CBIS-DDSM", "petfinder": "PetFinder"}


def dataset_ready(key: str, data_dir: Path) -> bool:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchmark_datasets import load_raw_dataset

    try:
        load_raw_dataset(key, data_dir)
        return True
    except Exception:
        return False


def _progress(count: int, block_size: int, total_size: int) -> None:
    if total_size > 0 and count % 200 == 0:
        sys.stdout.write("\r   %3d%%" % min(count * block_size * 100 // total_size, 100))
        sys.stdout.flush()


def download_direct(key: str, data_dir: Path) -> None:
    """Download a data set that is hosted on a public server (see ``DIRECT_DOWNLOADS``)."""
    spec = DIRECT_DOWNLOADS[key]
    target = data_dir / spec["target"]
    print("   downloading %s (%s) ..." % (spec["url"], spec["size"]))
    if spec["format"] == "zip":
        target.mkdir(parents=True, exist_ok=True)
        archive = target / spec["url"].rsplit("/", 1)[-1]
        urlretrieve(spec["url"], archive, _progress)
        print("\n   extracting %s" % archive)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        archive = target.with_name(target.name + ".download")
        urlretrieve(spec["url"], archive, _progress)
        print("\n   converting the OpenML parquet file to %s" % target.name)
        try:
            import pandas as pd
            pd.read_parquet(archive).to_csv(target, index=False)
        except ImportError as error:  # pyarrow is part of the "reproduce" extras
            raise ImportError("converting %s needs pandas and pyarrow (pip install pandas pyarrow)" % archive.name) from error
    archive.unlink()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", nargs="+", default=list(NAMES),
                        help="subset of: " + ", ".join(NAMES))
    args = parser.parse_args(argv)
    unknown = [key for key in args.dataset if key not in NAMES]
    if unknown:
        raise SystemExit("unknown dataset %s; choose from %s" % (unknown, ", ".join(NAMES)))
    args.data_dir.mkdir(parents=True, exist_ok=True)

    for key in args.dataset:
        print("== %s" % NAMES[key])
        if dataset_ready(key, args.data_dir):
            print("   ready: found under %s" % args.data_dir)
        elif key in DIRECT_DOWNLOADS:
            try:
                download_direct(key, args.data_dir)
                print("   done" if dataset_ready(key, args.data_dir) else "   downloaded, but the files could not be read")
            except Exception as error:  # network or disk problem
                print("   download failed: %s" % error)
                print("   fetch %s manually into %s/%s" % (
                    DIRECT_DOWNLOADS[key]["url"], args.data_dir, Path(DIRECT_DOWNLOADS[key]["target"]).parts[0]))
        else:
            print("   hosted on Kaggle and needs your Kaggle credentials; run:")
            print("     %s" % KAGGLE_COMMANDS[key].replace("<data-dir>", str(args.data_dir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
