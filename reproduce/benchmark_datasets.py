"""Tabular features, labels, texts and image paths of the five benchmark datasets.

The preprocessing reproduces the pipeline used for the paper:

* categorical columns are integer-encoded by their sorted unique values,
* missing numeric values are filled with 0 (Airbnb: with the column median),
* Cloth, Airbnb and Salary use 80 % of the rows of the original file (a fixed
  random subset), the other two datasets all rows,
* texts are the raw text columns joined by a space.

Each loader returns rows in the order in which the embedding cache expects
them. Downloads are described in ``download_data.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SUBSET_SEED = 42
SUBSET_FRACTION = 0.8


@dataclass
class RawDataset:
    key: str
    name: str
    x_tab: np.ndarray                          # (rows, features) float32
    y: np.ndarray                              # (rows,) int64
    feature_names: List[str]
    texts: Optional[List[str]] = None          # (rows,) raw texts
    image_paths: Optional[List[Optional[Path]]] = None
    image_mode: str = "RGB"                    # PIL mode used when opening the images
    image_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    image_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    source: str = ""
    citation: str = ""

    @property
    def n_rows(self) -> int:
        return int(len(self.y))

    @property
    def has_text(self) -> bool:
        return self.texts is not None

    @property
    def has_images(self) -> bool:
        return self.image_paths is not None


# ----------------------------------------------------------------------------- helpers
def _numeric(series: pd.Series, fill: str = "zero") -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce")
    if fill == "median" and not values.isna().all():
        return values.fillna(values.median()).to_numpy(dtype=np.float32)
    return values.fillna(0).to_numpy(dtype=np.float32)


def _categorical(series: pd.Series, fill_value: str) -> np.ndarray:
    filled = series.fillna(fill_value).astype(str)
    mapping = {value: index for index, value in enumerate(sorted(filled.unique()))}
    return filled.map(mapping).fillna(0).to_numpy(dtype=np.float32)


def _join_text(row: pd.Series, columns: Sequence[str], drop_nan_strings: bool = False) -> str:
    parts = [str(row[column]) for column in columns if pd.notna(row[column])]
    if drop_nan_strings:
        parts = [part for part in parts if part and part != "nan"]
    return " ".join(parts)


def _random_subset(n_rows: int) -> np.ndarray:
    """Row indices of the 80 % subset, in the permuted order used by the pipeline of the paper."""
    np.random.seed(SUBSET_SEED)
    indices = np.random.permutation(n_rows)
    return indices[:int(n_rows * SUBSET_FRACTION)]


def _single_csv(directory: Path, preferred: Sequence[str] = ()) -> Path:
    for name in preferred:
        if (directory / name).exists():
            return directory / name
    candidates = sorted(path for path in directory.glob("*.csv") if not path.name.startswith("."))
    if len(candidates) != 1:
        raise FileNotFoundError("expected exactly one CSV file in %s, found %s" % (
            directory, [path.name for path in candidates] or "none"))
    return candidates[0]


# ----------------------------------------------------------------------------- datasets
def load_cloth(directory: Path) -> RawDataset:
    """Women's E-Commerce Clothing Reviews: 5 tabular features, rating (1-5) as label, review title and text."""
    df = pd.read_csv(_single_csv(directory, ("Womens Clothing E-Commerce Reviews.csv",)))
    if "Rating" not in df.columns:
        raise ValueError("Cloth: column 'Rating' not found")
    label = (df["Rating"].fillna(3).astype(int) - 1).clip(0, 4).to_numpy(dtype=np.int64)

    names, columns = [], []
    for column in ("Age", "Positive Feedback Count"):
        if column in df.columns:
            names.append(column)
            columns.append(_numeric(df[column]))
    for column in ("Division Name", "Department Name", "Class Name"):
        if column in df.columns:
            names.append(column)
            columns.append(_categorical(df[column], "Unknown"))

    text_columns = [column for column in ("Title", "Review Text") if column in df.columns]
    texts = [_join_text(row, text_columns) for _, row in df.iterrows()]
    keep = _random_subset(len(df))
    return RawDataset(
        "cloth", "Cloth", np.column_stack(columns)[keep].astype(np.float32), label[keep], names,
        texts=[texts[i] for i in keep],
        source="https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews",
        citation="nicapotato. Women's E-Commerce Clothing Reviews. Kaggle, 2018.",
    )


def _parse_salary(value) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d+)\s*to\s*(\d+)", str(value).strip())
    if match:
        return float(match.group(2))
    cleaned = str(value).strip().replace("$", "").replace(",", "").replace("K", "000").replace("k", "000")
    return pd.to_numeric(pd.Series([cleaned]), errors="coerce").iloc[0]


def _parse_experience(value) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    match = re.search(r"(\d+)[-–]\s*(\d+)", text)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2
    match = re.search(r"(\d+)", text)
    return float(match.group(1)) if match else np.nan


def load_salary(directory: Path) -> RawDataset:
    """Data-scientist job postings: 5 tabular features, salary band (6 classes) parsed from 'salary'."""
    candidates = [path for pattern in ("*Train*.csv", "*train*.csv", "*.csv") for path in directory.glob(pattern)
                  if "test" not in path.name.lower()]
    if not candidates:
        raise FileNotFoundError("no training CSV file found in %s" % directory)
    csv_path = max(candidates, key=lambda path: path.stat().st_size)
    df = pd.read_csv(csv_path)

    if "salary_level" in df.columns:
        label = df["salary_level"].astype(int).to_numpy(dtype=np.int64)
    elif "salary" in df.columns:
        band = df["salary"].apply(_parse_salary)
        levels = sorted(band.dropna().unique())
        label = band.map({value: index for index, value in enumerate(levels)}).fillna(0).astype(int).to_numpy(dtype=np.int64)
    else:
        raise ValueError("Salary: neither 'salary' nor 'salary_level' column found")

    names, columns = [], []
    for column in ("job_type", "location", "job_desig"):
        if column in df.columns:
            names.append(column)
            columns.append(_categorical(df[column], "UNK"))
    if "company_name_encoded" in df.columns:
        names.append("company_name_encoded")
        columns.append(_numeric(df["company_name_encoded"]))
    if "experience" in df.columns:
        names.append("experience")
        columns.append(df["experience"].apply(_parse_experience).fillna(0).to_numpy(dtype=np.float32))

    text_columns = [column for column in ("job_description", "key_skills") if column in df.columns]
    texts = [_join_text(row, text_columns) for _, row in df.iterrows()]
    keep = _random_subset(len(df))
    return RawDataset(
        "salary", "Salary", np.column_stack(columns)[keep].astype(np.float32), label[keep], names,
        texts=[texts[i] for i in keep],
        source="https://www.kaggle.com/datasets/ankitkalauni/predict-the-data-scientists-salary-in-india",
        citation="ankitkalauni. Predict The Data Scientists Salary In India. Kaggle, 2021.",
    )


def load_airbnb(directory: Path) -> RawDataset:
    """Melbourne Airbnb listings (OpenML 46665): 15 tabular features, price decile (10 classes)."""
    csv_path = directory / "airbnb.csv"
    if not csv_path.exists():
        csv_path = _single_csv(directory)
    df = pd.read_csv(csv_path)

    if "price_level" not in df.columns:
        if "price" not in df.columns:
            raise ValueError("Airbnb: neither 'price' nor 'price_level' column found")
        price = pd.to_numeric(df["price"].astype(str).str.replace("$", "").str.replace(",", ""), errors="coerce")
        df["price_level"] = pd.qcut(price.fillna(price.median()), 10, labels=False)
    label = df["price_level"].fillna(0).astype(int).clip(0, 9).to_numpy(dtype=np.int64)

    names, columns = [], []
    for column in ("accommodates", "bathrooms", "bedrooms", "beds", "guests_included", "extra_people",
                   "minimum_nights", "number_of_reviews", "review_scores_rating", "host_response_rate",
                   "host_listings_count"):
        if column in df.columns:
            names.append(column)
            columns.append(_numeric(df[column], fill="median"))
    for column in ("room_type", "property_type", "city", "cancellation_policy", "bed_type"):
        if column in df.columns:
            names.append(column)
            columns.append(_categorical(df[column], "UNK"))

    text_columns = [column for column in ("description", "name", "neighborhood_overview") if column in df.columns]
    texts = [_join_text(row, text_columns, drop_nan_strings=True) for _, row in df.iterrows()]
    keep = _random_subset(len(df))
    return RawDataset(
        "airbnb", "Airbnb", np.column_stack(columns)[keep].astype(np.float32), label[keep], names,
        texts=[texts[i] for i in keep],
        source="https://www.openml.org/d/46665",
        citation="Shi et al. Benchmarking Multimodal AutoML for Tabular Data with Text Fields. NeurIPS 2021.",
    )


def _cbis_image_path(row: pd.Series, column: str, csv_dir: Path, data_dir: Path) -> Optional[Path]:
    jpeg_dir = data_dir / "jpeg"
    if not jpeg_dir.exists():
        jpeg_dir = data_dir
    parts = str(row[column]).replace("\\", "/").split("/")
    series_uid = None
    for part in parts:
        if part.startswith("1.3.6.1.4.1.9590"):
            series_uid = part  # the last matching path component is the series UID
    if series_uid and (jpeg_dir / series_uid).exists():
        images = sorted((jpeg_dir / series_uid).glob("*.jpg")) or sorted((jpeg_dir / series_uid).glob("*.jpeg"))
        if images:
            return images[0]  # first image of the series
    by_name = list(data_dir.rglob(Path(str(row[column])).name.replace(".dcm", ".jpg")))
    return by_name[0] if by_name else None


def load_cbis_ddsm(directory: Path) -> RawDataset:
    """CBIS-DDSM mammograms, mass-training subset: 6 clinical features, benign/malignant, ROI crops."""
    csv_path = directory / "csv" / "mass_case_description_train_set.csv"
    if not csv_path.exists():
        candidates = [path for path in directory.rglob("*.csv")
                      if "mass" in path.name.lower() and "train" in path.name.lower()]
        if not candidates:
            raise FileNotFoundError("mass_case_description_train_set.csv not found under %s" % directory)
        csv_path = candidates[0]
    df = pd.read_csv(csv_path)

    pathology = next((column for column in df.columns if "pathology" in column.lower()), None)
    if pathology is None:
        raise ValueError("CBIS-DDSM: no pathology column found")
    label_map = {"BENIGN": 0, "BENIGN_WITHOUT_CALLBACK": 0, "MALIGNANT": 1}
    label = df[pathology].map(label_map)
    df = df[label.notna()].reset_index(drop=True)
    label = label.dropna().astype(int).to_numpy(dtype=np.int64)

    wanted = ["breast_density", "breast", "image_view", "subtlety", "left or right breast", "image view",
              "mass_shape", "mass_margin", "mass shape", "mass margins"]
    names, columns = [], []
    for column in [column for column in wanted if column in df.columns]:
        series = df[column].fillna("UNK").astype(str)
        names.append(column)
        if column in ("subtlety", "breast_density"):
            columns.append(pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(dtype=np.float32))
        else:
            columns.append(_categorical(df[column], "UNK"))

    image_column = next((column for column in ("cropped_image_file_path", "cropped image file path",
                                               "image_file_path", "image file path") if column in df.columns), None)
    image_paths = ([_cbis_image_path(row, image_column, csv_path.parent, directory) for _, row in df.iterrows()]
                   if image_column else [None] * len(df))
    return RawDataset(
        "cbis_ddsm", "CBIS-DDSM", np.column_stack(columns).astype(np.float32), label, names,
        image_paths=image_paths, image_mode="L", image_mean=(0.5, 0.5, 0.5), image_std=(0.5, 0.5, 0.5),
        source="https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset",
        citation="Lee et al. A curated mammography data set for use in computer-aided detection and diagnosis "
                 "research. Scientific Data 4:170177, 2017.",
    )


def _petfinder_image_index(image_dir: Path) -> Dict[str, Path]:
    """PetID -> photo with the smallest photo number (``<PetID>-1.jpg`` before ``<PetID>-2.jpg``)."""
    index: Dict[str, Tuple[int, Path]] = {}
    for path in image_dir.glob("*.jpg"):
        stem = path.stem
        pet_id, _, suffix = stem.partition("-")
        number = int(suffix) if suffix.isdigit() else 0
        if pet_id not in index or number < index[pet_id][0]:
            index[pet_id] = (number, path)
    return {pet_id: path for pet_id, (number, path) in index.items()}


def load_petfinder(directory: Path) -> RawDataset:
    """PetFinder.my adoption listings: 19 tabular features, adoption speed (5 classes), photo and description."""
    csv_path = directory / "train" / "train.csv"
    if not csv_path.exists():
        csv_path = directory / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError("train/train.csv not found under %s" % directory)
    df = pd.read_csv(csv_path)
    if "AdoptionSpeed" not in df.columns:
        raise ValueError("PetFinder: column 'AdoptionSpeed' not found")
    label = df["AdoptionSpeed"].fillna(0).astype(int).to_numpy(dtype=np.int64)

    names, columns = [], []
    for column in ("Age", "Quantity", "Fee", "VideoAmt", "PhotoAmt"):
        if column in df.columns:
            names.append(column)
            columns.append(_numeric(df[column]))
    for column in ("Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize",
                   "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State"):
        if column in df.columns:
            names.append(column)
            columns.append(_categorical(df[column], "Unknown"))

    texts = df["Description"].fillna("").astype(str).tolist() if "Description" in df.columns else [""] * len(df)
    image_dir = directory / "train_images"
    if not image_dir.exists():
        image_dir = directory.parent / "train_images"
    if "PetID" in df.columns and image_dir.exists():
        image_index = _petfinder_image_index(image_dir)
        image_paths = [image_index.get(str(pet_id)) for pet_id in df["PetID"]]
    else:
        image_paths = [None] * len(df)
    return RawDataset(
        "petfinder", "PetFinder", np.column_stack(columns).astype(np.float32), label, names,
        texts=texts, image_paths=image_paths,
        source="https://www.kaggle.com/competitions/petfinder-adoption-prediction",
        citation="PetFinder.my. PetFinder.my Adoption Prediction. Kaggle competition, 2019.",
    )


LOADERS = {"cloth": load_cloth, "airbnb": load_airbnb, "salary": load_salary,
           "cbis_ddsm": load_cbis_ddsm, "petfinder": load_petfinder}
DIRECTORIES = {"cloth": ("Cloth", "cloth"), "airbnb": ("Airbnb", "airbnb"), "salary": ("Salary", "salary"),
               "cbis_ddsm": ("CBIS-DDSM", "cbis_ddsm"), "petfinder": ("PetFinder", "petfinder")}


def load_raw_dataset(key: str, data_dir: Path) -> RawDataset:
    """Load dataset ``key`` from ``data_dir/<dataset directory>`` (``Salary/Data`` is also accepted)."""
    if key not in LOADERS:
        raise ValueError("unknown dataset %r; choose from %s" % (key, ", ".join(LOADERS)))
    for name in DIRECTORIES[key]:
        directory = data_dir / name
        if (directory / "Data").is_dir() and not list(directory.glob("*.csv")):
            directory = directory / "Data"
        if directory.is_dir():
            return LOADERS[key](directory)
    raise FileNotFoundError("no directory %s found under %s" % (" or ".join(DIRECTORIES[key]), data_dir))


def split_indices(n_rows: int, seed: int = SUBSET_SEED) -> Dict[str, np.ndarray]:
    """Row indices of the 60/20/20 train/validation/test split used in the paper."""
    indices = np.random.RandomState(seed).permutation(n_rows)
    n_train, n_val = int(n_rows * 0.6), int(n_rows * 0.2)
    return {"train_idx": indices[:n_train], "val_idx": indices[n_train:n_train + n_val], "test_idx": indices[n_train + n_val:]}
