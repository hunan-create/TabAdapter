# TabAdapter

TabAdapter turns pretrained text or image embeddings into a small set of
scalar columns that a tabular foundation model (TabICL, TabPFN, ...) can use
next to the regular table features. Training is unsupervised - a
reconstruction loss and a decorrelation penalty on the embeddings alone - so
the downstream model is neither retrained nor modified.

This is the code for the paper

> **TabAdapter: Unsupervised Column Compression for Extending Tabular
> Foundation Models to Multimodal Data.** Nan Hu, Guijian Tang, Ziyin Huang,
> Huibin Tan, Ji Wang, Wanrong Huang. AAAI 2027.

## Installation

Python 3.10 or newer with PyTorch 2.0 or newer.

```bash
pip install .                     # the library: torch, numpy, scikit-learn
pip install -e ".[reproduce,test]"  # plus TabICL, the encoders and pytest for the scripts below
```

## Quick start

```python
import numpy as np
from tabadapter import TabAdapter

adapter = TabAdapter().fit(train_embeddings)         # (n_train, dim) array; no labels
train_columns = adapter.transform(train_embeddings)  # (n_train, K + 1)
test_columns = adapter.transform(test_embeddings)    # any number of rows, one row at a time works

X_train = np.hstack([train_tabular, train_columns])  # append to the table
X_test = np.hstack([test_tabular, test_columns])     # then fit any tabular model
```

`examples/quickstart.py` runs this end to end on a synthetic task in a few
seconds on the CPU; `examples/own_data.py` shows where your own data go.

Useful options:

```python
TabAdapter(columns=32)                   # fixed number of columns instead of the PCA-based choice
TabAdapter(epochs=10, device="cpu")      # shorter training, no GPU
TabAdapter(decorrelation_weight=0.0)     # reconstruction loss only
TabAdapter(include_confidence=False)     # K columns instead of K + 1
adapter.save("adapter.pt"); TabAdapter.load("adapter.pt")
```

All hyper-parameters are listed in `tabadapter/config.py`.

## How it works

1. **Column count.** A PCA of the training embeddings determines `K`: the
   smallest number of components that explain 99 % of the variance, clipped to
   `[8, 120]`.
2. **Network.** A shared torso (LayerNorm, 256 and 128 hidden units with GELU,
   dropout 0.1) is followed by `K` linear heads of one unit each. The heads are
   initialized by ridge-regressing the PCA scores on the features of the
   randomly initialized torso.
3. **Training.** For 30 epochs, AdamW (learning rate 1e-3, weight decay 1e-4,
   batch size 128, cosine annealing) minimizes the cosine reconstruction error
   of a small decoder plus `0.5` times the mean squared off-diagonal
   correlation of the columns.
4. **Output.** Each row is mapped to `K` standardized columns, scaled by a
   confidence value in `[0.1, 1]` that is derived from the norm of the columns,
   plus that confidence value as one further column.

The columns are standardized with statistics of the training embeddings that
are frozen after training (`protocol="inductive"`, the default), so every row
is mapped on its own and `transform` gives the same result for a single row, a
batch or the whole data set. The experiment scripts of the paper standardized
each evaluation batch by its own statistics; `protocol="paper"` reproduces
that behaviour and needs at least two rows per call.

## Reproducing the paper

The scripts in `reproduce/` rebuild the benchmark of the paper from public
data. Run them from the repository root.

### 1. Download the data

```bash
python reproduce/download_data.py --data-dir data
```

Airbnb (OpenML) and PetFinder (AutoGluon S3 bucket) are downloaded directly.
Cloth, Salary and CBIS-DDSM are hosted on Kaggle; the script prints the
`kaggle` command for each. The pretrained weights (ELECTRA, ResNet-50, TabICL)
are fetched from the Hugging Face and PyTorch hubs when they are first used.

| Dataset | Rows | Tabular features | Classes | Auxiliary modality | Source |
|---|---:|---:|---:|---|---|
| Cloth | 18,788 | 5 | 5 | review text | [Kaggle](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) |
| Airbnb | 14,652 | 15 | 10 | listing description | [OpenML 46665](https://www.openml.org/d/46665) |
| Salary | 15,841 | 5 | 6 | job description | [Kaggle](https://www.kaggle.com/datasets/ankitkalauni/predict-the-data-scientists-salary-in-india) |
| CBIS-DDSM | 1,318 | 6 | 2 | mammogram (ROI crop) | [Kaggle](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset) |
| PetFinder | 14,993 | 19 | 5 | pet photo and description | [Kaggle](https://www.kaggle.com/competitions/petfinder-adoption-prediction) |

The datasets keep the licences of their providers; cite them as listed in
`reproduce/benchmark_datasets.py` when you use the benchmark.

### 2. Build the embedding caches

```bash
python reproduce/prepare_embeddings.py --dataset all --data-dir data --out-dir data/cache
```

Texts are encoded with the `[CLS]` token of `google/electra-base-discriminator`
and images with the pooled features of a ResNet-50 (ImageNet V2 weights).
As in the pipeline used for the paper, texts are encoded in batches of 64
without an attention mask and the vectors are mapped to 192-d by untrained
linear layers. `reproduce/paper_projections.npz` holds the layers that were
used for the paper, so the rebuilt caches of Cloth, Airbnb, Salary and
PetFinder match the caches behind the tables of the paper up to floating-point
error. `--mask-padding`, `--image-encoder dinov2`, `--projection seeded` and
`--embed-dim` build the corresponding variants, with newly drawn layers where
the encoder vectors change; section D of `expected_results.md` lists how they
change the accuracies. The script writes
`<dataset>_precomputed.pt` files with the tabular features, labels, embeddings
and the 60/20/20 split. The tabular preprocessing and the split are
reproduced exactly from the paper's benchmark.

### 3. Run the benchmark

```bash
python reproduce/run_benchmark.py --data-dir data/cache      # Table 1
python reproduce/run_ablation.py --data-dir data/cache       # Table 2
```

TabICL v2 is downloaded from the Hugging Face Hub on first use
(`--tabicl-ckpt` points to a local checkpoint). TabICL reuses the computations
of the training set by default; `--no-tabicl-kv-cache` turns that off, makes
the larger data sets many times slower and changes the predictions only by
floating-point noise. `--seeds 42 43 44 45 46` gives multi-seed statistics
and `--skip-baselines` leaves out the PCA and raw-embedding columns. On one
RTX 5090, Table 1 with a single seed takes about ten minutes and Table 2 about
half an hour.

Results obtained with this release are in
[`reproduce/results/expected_results.md`](reproduce/results/expected_results.md).

## Relation to the experiment code of the paper

The library is a re-implementation of the adapter that produced the results of
the paper. `tests/test_reference_equivalence.py` keeps a verbatim copy of that
code and checks that both train to bit-identical weights and produce
bit-identical columns on the CPU.

Three deliberate differences make the adapter usable outside the experiments:

* **Inductive inference.** The experiment code standardized the columns with
  the statistics of whatever batch it was given, which needs whole data sets
  at once. The release freezes the statistics of the training embeddings after
  training instead. On training rows both agree to floating-point precision;
  `protocol="paper"` gives the original behaviour.
* **Columns without variance map to zero.** When every embedding is identical
  (as for the image embeddings of CBIS-DDSM in the paper's benchmark), the
  original code returned arbitrary constants produced by rounding noise.
* **RNG isolation.** `fit` seeds its own random stream and leaves the global
  generators untouched.

Two properties of the method are worth knowing when using it. The confidence
value is computed by a small randomly initialized network that receives no
gradient from the unsupervised objective, so it stays at its initialization
and is a fixed function of the column norm; this is how the experiments in the
paper were run. And the 192-d embeddings of the benchmark come from an
untrained random projection of the encoder outputs, not from PCA.

### The embedding caches of the paper

The caches behind the tables of the paper differ from the caches this release
builds in two ways; `reproduce/results/expected_results.md` lists the
accuracies obtained with both.

* **Images.** The pipeline that built them loaded DINOv2 only when its weights
  were available and silently fell back to ResNet-50. The image embeddings of
  the paper therefore come from ResNet-50, and this release defaults to
  ResNet-50; `--image-encoder dinov2` encodes the images with DINOv2 ViT-B/14
  at 224 x 224.
* **CBIS-DDSM.** In the caches of the paper the image embedding of this data
  set is a constant vector: the pipeline found its CSV file but none of its
  images. Every method therefore scores the tabular baseline on CBIS-DDSM in
  the paper. This release encodes the mammograms and draws a new projection
  layer for them.

The untrained linear layers behind the caches of the paper were drawn from an
unseeded generator. This release ships the layers recovered from those caches
by linear regression (`reproduce/paper_projections.npz`); rebuilt caches agree
with them to a relative error below 1e-5.

## Repository layout

```
tabadapter/            the library (config, model, column selection, initialization, losses, estimator)
reproduce/             download, preprocessing, encoders, benchmark and ablation scripts
reproduce/results/     numbers obtained with this release
examples/              quick start and a template for own data
tests/                 unit tests and the equivalence check against the paper's code
```

## Citation

```bibtex
@inproceedings{hu2027tabadapter,
  title     = {{TabAdapter}: Unsupervised Column Compression for Extending Tabular Foundation Models to Multimodal Data},
  author    = {Hu, Nan and Tang, Guijian and Huang, Ziyin and Tan, Huibin and Wang, Ji and Huang, Wanrong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT. The benchmark data sets and the pretrained encoders and tabular models
have their own licences.
