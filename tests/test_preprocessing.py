"""Tests of the tabular preprocessing in ``reproduce/benchmark_datasets.py``.

The loaders are checked against synthetic files; the helpers against the
behaviour of the pipeline of the paper (fixed 80 % subset, sorted integer
encoding, 60/20/20 split).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")  # the loaders of the reproduce scripts need it

import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reproduce"))

import benchmark_datasets as bd  # noqa: E402


def test_random_subset_matches_the_pipeline_of_the_paper():
    np.random.seed(42)
    expected = np.random.permutation(1000)[:800]
    subset = bd._random_subset(1000)
    assert subset.shape == (800,)
    assert np.array_equal(subset, expected)                       # the permuted order is kept
    assert np.array_equal(bd._random_subset(1000), expected)      # independent of the global RNG state
    assert len(np.unique(subset)) == 800 and subset.max() < 1000


def test_split_indices_partition_the_rows():
    split = bd.split_indices(1318)
    expected = np.random.RandomState(42).permutation(1318)
    assert [len(split[name]) for name in ("train_idx", "val_idx", "test_idx")] == [790, 263, 265]
    assert np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(1318))
    assert np.array_equal(split["train_idx"], expected[:790])


def test_numeric_and_categorical_encoding():
    values = pd.Series([3.0, np.nan, 1.0, 7.5])
    assert bd._numeric(values).tolist() == [3.0, 0.0, 1.0, 7.5]
    assert bd._numeric(values, fill="median").tolist() == [3.0, 3.0, 1.0, 7.5]
    categories = bd._categorical(pd.Series(["b", None, "a", "c", "b"]), "UNK")
    assert categories.tolist() == [2.0, 0.0, 1.0, 3.0, 2.0]       # sorted unique values (uppercase first), missing -> fill value


def test_salary_and_experience_parsing():
    assert bd._parse_salary("0to3") == 3.0
    assert bd._parse_salary("25to50") == 50.0
    assert np.isnan(bd._parse_salary(None))
    assert bd._parse_experience("5-10 yrs") == 7.5
    assert bd._parse_experience("3 years") == 3.0
    assert np.isnan(bd._parse_experience("not disclosed"))
    assert np.isnan(bd._parse_experience(np.nan))


def test_join_text():
    row = pd.Series({"a": "first", "b": np.nan, "c": "third", "d": "nan"})
    assert bd._join_text(row, ["a", "b", "c"]) == "first third"
    assert bd._join_text(row, ["a", "d"], drop_nan_strings=True) == "first"


def _write_cloth(directory: Path, n_rows: int = 50) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    frame = pd.DataFrame({
        "Clothing ID": np.arange(n_rows), "Rating": rng.randint(1, 6, n_rows), "Age": rng.randint(18, 80, n_rows),
        "Positive Feedback Count": np.zeros(n_rows), "Division Name": rng.choice(["General", "Petite"], n_rows),
        "Department Name": "Tops", "Class Name": rng.choice(["Dresses", "Knits"], n_rows),
        "Title": ["title %d" % index for index in range(n_rows)], "Review Text": ["text %d" % index for index in range(n_rows)],
    })
    frame.loc[3, "Rating"] = np.nan
    path = directory / "Womens Clothing E-Commerce Reviews.csv"
    frame.to_csv(path, index=False)
    return path


def test_load_cloth(tmp_path):
    _write_cloth(tmp_path)
    raw = bd.load_cloth(tmp_path)
    assert raw.key == "cloth" and raw.n_rows == 40 and raw.has_text and not raw.has_images
    assert raw.feature_names == ["Age", "Positive Feedback Count", "Division Name", "Department Name", "Class Name"]
    assert raw.x_tab.shape == (40, 5) and raw.x_tab.dtype == np.float32 and raw.y.shape == (40,)
    assert set(np.unique(raw.y)) <= set(range(5)) and raw.y.min() >= 0
    keep = bd._random_subset(50)
    full = pd.read_csv(tmp_path / "Womens Clothing E-Commerce Reviews.csv")
    assert raw.texts[0] == "title %d text %d" % (keep[0], keep[0])
    assert np.array_equal(raw.x_tab[:, 2], full["Division Name"].map({"General": 0, "Petite": 1}).to_numpy()[keep])
    assert raw.y[3] == int(full["Rating"].fillna(3).astype(int).to_numpy()[keep][3]) - 1


def test_load_salary(tmp_path):
    rng = np.random.RandomState(1)
    frame = pd.DataFrame({
        "salary": rng.choice(["0to3", "3to6", "6to9", "9to12", "12to15", "25to50"], 60),
        "job_type": rng.choice(["full time", "intern"], 60), "location": "Delhi", "job_desig": "analyst",
        "company_name_encoded": np.arange(60), "experience": ["%d-%d yrs" % (index % 5, index % 5 + 3) for index in range(60)],
        "job_description": ["description %d" % index for index in range(60)], "key_skills": "python",
    })
    frame.to_csv(tmp_path / "Final_Train_Dataset.csv", index=False)
    raw = bd.load_salary(tmp_path)
    assert raw.n_rows == 48 and raw.feature_names == ["job_type", "location", "job_desig", "company_name_encoded", "experience"]
    assert set(np.unique(raw.y).tolist()) == set(range(6))
    keep = bd._random_subset(60)                                  # raw row i is original row keep[i]
    assert raw.x_tab[0, 4] == float(keep[0] % 5) + 1.5
    assert raw.texts[0] == "description %d python" % keep[0]


def test_load_petfinder_with_missing_photos(tmp_path):
    (tmp_path / "train").mkdir()
    frame = pd.DataFrame({"PetID": ["a", "b", "c"], "AdoptionSpeed": [0, 2, 4], "Age": [1, 2, 3], "Quantity": 1, "Fee": 0,
                          "VideoAmt": 0, "PhotoAmt": [2, 1, 0], "Type": [1, 2, 1], "Breed1": [5, 5, 9], "Breed2": 0,
                          "Gender": [1, 2, 1], "Color1": 1, "Color2": 0, "Color3": 0, "MaturitySize": 2, "FurLength": 1,
                          "Vaccinated": [1, 2, 1], "Dewormed": 1, "Sterilized": 2, "Health": 1, "State": 41326,
                          "Description": ["first", None, "third"]})
    frame.to_csv(tmp_path / "train" / "train.csv", index=False)
    images = tmp_path / "train_images"
    images.mkdir()
    image = pytest.importorskip("PIL.Image")
    for name in ("a-2.jpg", "a-1.jpg", "b-1.jpg"):
        image.new("RGB", (8, 8)).save(images / name)
    raw = bd.load_petfinder(tmp_path)
    assert raw.n_rows == 3 and raw.has_text and raw.has_images and raw.image_mode == "RGB"
    assert raw.texts == ["first", "", "third"]
    assert [None if path is None else path.name for path in raw.image_paths] == ["a-1.jpg", "b-1.jpg", None]  # smallest photo number
    assert raw.x_tab.shape == (3, 19) and raw.y.tolist() == [0, 2, 4]


def test_cbis_image_path_lookup(tmp_path):
    uid = "1.3.6.1.4.1.9590.107.0.1"
    (tmp_path / "jpeg" / uid).mkdir(parents=True)
    (tmp_path / "jpeg" / uid / "1.jpg").write_bytes(b"")
    (tmp_path / "jpeg" / "other").mkdir()
    (tmp_path / "jpeg" / "other" / "2.jpg").write_bytes(b"")
    row = pd.Series({"path": "1.3.6.1.4.1.9590.16.0.2/%s/000000.dcm" % uid})
    assert bd._cbis_image_path(row, "path", tmp_path, tmp_path) == tmp_path / "jpeg" / uid / "1.jpg"   # first image of the series
    row = pd.Series({"path": "1.3.6.1.4.1.9590.16.0.2/000001.dcm"})
    assert bd._cbis_image_path(row, "path", tmp_path, tmp_path) is None                               # unknown series, no file name match
    (tmp_path / "jpeg" / "other" / "000001.jpg").write_bytes(b"")
    assert bd._cbis_image_path(row, "path", tmp_path, tmp_path) == tmp_path / "jpeg" / "other" / "000001.jpg"   # by file name


def test_unknown_dataset_and_missing_directory(tmp_path):
    with pytest.raises(ValueError):
        bd.load_raw_dataset("mnist", tmp_path)
    with pytest.raises(FileNotFoundError):
        bd.load_raw_dataset("cloth", tmp_path)
