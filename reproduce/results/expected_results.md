# Results obtained with this release

Test accuracy of TabICL v2 on the five data sets of the paper. Every column after the first one adds the named extra columns to the tabular features; numbers in parentheses are the values reported in the paper.

**Setup.** Python 3.10; PyTorch 2.12 (CUDA 12.8); TabICL 2.1.1 with the checkpoint `tabicl-classifier-v2-20260212.ckpt`; transformers 5.12; timm 1.0.27; scikit-learn 1.7; one NVIDIA RTX 5090 (32 GB) that was shared with other jobs. The scripts were run as described in the README, with TabICL reusing the computations of the training set (their default) and TabAdapter trained with seed 42 unless stated otherwise.

## A. Caches of the paper

The embedding caches that the tables of the paper were computed from. They are not part of this release; section B shows that the caches built by this release are the same up to floating-point error on four of the five data sets.

| Dataset | TabICL only | + TabAdapter | + TabAdapter (paper protocol) | + PCA scores | + raw embeddings | K | Params | Train s |
|---|---|---|---|---|---|---|---|---|
| Cloth | 0.5589 (0.5589) | 0.6161 (0.6209) | 0.6167 | - | - | 107 | 96,540 | 187 |
| Airbnb | 0.3627 (0.3637) | 0.3917 (0.3937) | 0.3924 | - | - | 87 | 93,960 | 213 |
| Salary | 0.4553 (0.4572) | 0.4626 (0.4642) | 0.4629 | - | - | 120 | 98,217 | 254 |
| CBIS-DDSM | 0.8566 (0.8566) | 0.8566 (0.8566) | 0.8566 | 0.8566 | 0.8604 | 8 | 83,769 | 6 |
| PetFinder | 0.4153 (0.4170) | 0.4303 (0.4253) | 0.4307 | - | - | 120 | 98,217 | 249 |
| **Mean** | 0.5298 | 0.5515 | 0.5518 | - | - | | | |

Gain of TabAdapter over TabICL only, in percentage points: Cloth +5.72, Airbnb +2.90, Salary +0.73, CBIS-DDSM +0.00, PetFinder +1.50; mean +2.17 (paper: Cloth +6.20, Airbnb +3.00, Salary +0.70, CBIS-DDSM +0.00, PetFinder +0.83; mean +2.15).

TabICL only is within 0.19 pp of the paper on every data set. TabAdapter differs by between -0.48 pp (Cloth) and +0.50 pp (PetFinder). The inductive protocol and the protocol of the paper differ by at most 0.07 pp. Every method scores exactly the tabular baseline on CBIS-DDSM because the image embedding of that data set is a constant vector in these caches.

## B. Caches rebuilt with this release

Built with `reproduce/prepare_embeddings.py` and its default options. For Cloth, Airbnb, Salary and PetFinder they match the caches of the paper with a relative error below 1e-5 and carry the same tabular features, labels and split; the differences to section A therefore come from running the training of TabAdapter and TabICL again, neither of which is bit-wise reproducible on a GPU. CBIS-DDSM is the exception: its mammograms are encoded here, which turns the constant image embedding of the paper into 1,318 different ones.

| Dataset | TabICL only | + TabAdapter | + TabAdapter (paper protocol) | + PCA scores | + raw embeddings | K | Params | Train s | Total s |
|---|---|---|---|---|---|---|---|---|---|
| Cloth | 0.5589 (0.5589) | 0.6119 (0.6209) | 0.6116 | 0.6268 | 0.6193 | 107 | 96,540 | 64 | 123 |
| Airbnb | 0.3627 (0.3637) | 0.3910 (0.3937) | 0.3910 | 0.3869 | 0.3835 | 87 | 93,960 | 51 | 136 |
| Salary | 0.4553 (0.4572) | 0.4632 (0.4642) | 0.4629 | 0.4667 | 0.4686 | 120 | 98,217 | 109 | 174 |
| CBIS-DDSM | 0.8566 (0.8566) | 0.8453 (0.8566) | 0.8453 | 0.8453 | 0.8377 | 105 | 96,282 | 11 | 21 |
| PetFinder | 0.4153 (0.4170) | 0.4307 (0.4253) | 0.4313 | 0.4347 | 0.4320 | 120 | 98,217 | 64 | 107 |
| **Mean** | 0.5298 | 0.5484 | 0.5484 | 0.5521 | 0.5482 | | | |

Gain of TabAdapter over TabICL only, in percentage points: Cloth +5.29, Airbnb +2.83, Salary +0.79, CBIS-DDSM -1.13, PetFinder +1.53; mean +1.86 (paper: Cloth +6.20, Airbnb +3.00, Salary +0.70, CBIS-DDSM +0.00, PetFinder +0.83; mean +2.15).

With the images encoded, the image-derived columns lower the accuracy on CBIS-DDSM from 0.8566 to 0.8453 for TabAdapter (3 of 265 test rows), to 0.8453 for the PCA scores and to 0.8377 for the raw embeddings.

With one seed, the whole run took 9.3 minutes (0.4 to 2.9 minutes per data set; TabICL is fitted five times per data set in this table).

The two training-free baselines follow the description in the paper: PCA scores with as many components as TabAdapter's `K`, standardized with the training rows, and the raw 192-d embeddings. The PCA-based baseline reported in the paper (CoMET) used at most 50 components, chose their number on the test set and standardized the scores with the statistics of all rows, so its numbers are not comparable to this column.

TabAdapter is ahead of both baselines on Airbnb, level with them on CBIS-DDSM and behind them on Cloth, Salary, PetFinder.

## C. Component ablation (Table 2)

Every variant changes one component of TabAdapter (`reproduce/run_ablation.py`) and is evaluated on the caches of the paper; TabICL is fitted on tabular features plus the adapter columns.

| Variant | Cloth | Airbnb | Salary | CBIS-DDSM | PetFinder | Mean | Change vs full | Change in the paper |
|---|---|---|---|---|---|---|---|---|
| full | 0.6161 (0.6209) | 0.3920 (0.3937) | 0.4629 (0.4642) | 0.8566 (0.8566) | 0.4307 (0.4253) | 0.5517 | +0.0000 | +0.0000 |
| no_pca_init | 0.6180 (0.6127) | 0.3876 (0.3907) | 0.4686 (0.4629) | 0.8566 (0.8566) | 0.4280 (0.4310) | 0.5518 | +0.0001 | -0.0014 |
| no_decorrelation | 0.6092 (0.6135) | 0.3818 (0.3852) | 0.4658 (0.4636) | 0.8566 (0.8566) | 0.4250 (0.4350) | 0.5477 | -0.0040 | -0.0014 |
| narrow_torso | 0.6012 (0.6004) | 0.3869 (0.3900) | 0.4651 (0.4626) | 0.8566 (0.8566) | 0.4293 (0.4390) | 0.5478 | -0.0038 | -0.0024 |
| fixed_columns | 0.6026 (0.5959) | 0.3900 (0.3814) | 0.4582 (0.4585) | 0.8566 (0.8566) | 0.4327 (0.4337) | 0.5480 | -0.0037 | -0.0069 |


Removing the decorrelation penalty, the 128-d bottleneck or the PCA-based column count lowers the accuracy on Cloth and Airbnb, as in the paper. On Salary and PetFinder the variants lie within about 0.6 pp of each other in both the paper and this run, so their order is not stable.

## D. Variants of the embedding caches

Each variant changes one option of `reproduce/prepare_embeddings.py`; everything else is as in section B. Where an option changes the encoder outputs of a modality, that modality gets a newly drawn projection layer.

### D1. Images encoded with DINOv2 ViT-B/14 (`--image-encoder dinov2`)

ResNet-50 is the encoder behind the caches of the paper.

| Dataset | TabICL only | + TabAdapter | + TabAdapter (paper protocol) | + PCA scores | + raw embeddings | K | Params |
|---|---|---|---|---|---|---|---|
| CBIS-DDSM | 0.8566 | 0.8453 | 0.8453 | 0.8453 | 0.8491 | 117 | 97,830 |
| PetFinder | 0.4153 | 0.4227 | 0.4227 | 0.4207 | 0.4167 | 120 | 98,217 |

Gain of TabAdapter over TabICL only, in percentage points: CBIS-DDSM -1.13, PetFinder +0.73; mean -0.20.

With ResNet-50 (section B) the gain on PetFinder is +1.53 pp; CBIS-DDSM stays below the tabular baseline with either encoder.


### D2. Texts encoded with an attention mask (`--mask-padding`)

The pipeline of the paper passed only the token ids to ELECTRA, so the padded positions were attended to and an embedding depends on the other texts of its batch. This option masks the padding.

| Dataset | TabICL only | + TabAdapter | + TabAdapter (paper protocol) | + PCA scores | + raw embeddings | K | Params |
|---|---|---|---|---|---|---|---|
| Cloth | 0.5589 | 0.6387 | 0.6385 | 0.6435 | 0.6403 | 120 | 98,217 |
| Airbnb | 0.3627 | 0.3917 | 0.3910 | 0.3869 | 0.3825 | 120 | 98,217 |
| Salary | 0.4553 | 0.4525 | 0.4522 | 0.4620 | 0.4626 | 120 | 98,217 |
| PetFinder | 0.4153 | 0.4473 | 0.4477 | 0.4377 | 0.4420 | 120 | 98,217 |

Gain of TabAdapter over TabICL only, in percentage points: Cloth +7.98, Airbnb +2.90, Salary -0.28, PetFinder +3.20; mean +3.45.

- Cloth: TabAdapter 0.6119 with the pipeline of the paper (section B), 0.6387 with masked padding; five seeds 0.6393 +/- 0.0022 against 0.6134 +/- 0.0019.
- Airbnb: TabAdapter 0.3910 with the pipeline of the paper (section B), 0.3917 with masked padding; five seeds 0.3917 +/- 0.0005 against 0.3870 +/- 0.0021.
- Salary: TabAdapter 0.4632 with the pipeline of the paper (section B), 0.4525 with masked padding; five seeds 0.4596 +/- 0.0043 against 0.4632 +/- 0.0048.
- PetFinder: TabAdapter 0.4307 with the pipeline of the paper (section B), 0.4473 with masked padding; five seeds 0.4392 +/- 0.0049 against 0.4299 +/- 0.0028.


### D3. Newly drawn projection layers (`--projection seeded`)

The untrained layers behind the caches of the paper were not seeded. This variant replaces them by newly drawn ones, which keeps the encoder outputs but projects them onto different random directions.

| Dataset | TabICL only | + TabAdapter | + TabAdapter (paper protocol) | + PCA scores | + raw embeddings | K | Params | Train s |
|---|---|---|---|---|---|---|---|---|
| Cloth | 0.5589 | 0.6135 | 0.6135 | 0.6273 | 0.6278 | 106 | 96,411 | 46 |
| Airbnb | 0.3627 | 0.3893 | 0.3896 | 0.3924 | 0.3896 | 86 | 93,831 | 41 |
| Salary | 0.4553 | 0.4645 | 0.4642 | 0.4692 | 0.4664 | 120 | 98,217 | 67 |
| CBIS-DDSM | 0.8566 | 0.8453 | 0.8453 | 0.8415 | 0.8377 | 105 | 96,282 | 6 |
| PetFinder | 0.4153 | 0.4300 | 0.4300 | 0.4317 | 0.4313 | 120 | 98,217 | 70 |
| **Mean** | 0.5298 | 0.5485 | 0.5485 | 0.5524 | 0.5506 | | | |

Gain of TabAdapter over TabICL only, in percentage points: Cloth +5.45, Airbnb +2.66, Salary +0.92, CBIS-DDSM -1.13, PetFinder +1.47; mean +1.87.

TabAdapter stays within 0.17 pp of section B on every data set; the PCA scores and the raw embeddings, which use the projected vectors directly, move by up to 0.85 pp.

## E. Five seeds for TabAdapter

`--seeds 42 43 44 45 46` on the caches of section B; TabICL only does not depend on the seed.

| Dataset | TabICL only | + TabAdapter, five seeds | Smallest to largest seed | Paper |
|---|---|---|---|---|
| Cloth | 0.5589 | 0.6134 +/- 0.0019 | 0.6116 to 0.6169 | 0.6209 |
| Airbnb | 0.3627 | 0.3870 +/- 0.0021 | 0.3849 to 0.3910 | 0.3937 |
| Salary | 0.4553 | 0.4632 +/- 0.0048 | 0.4553 to 0.4702 | 0.4642 |
| CBIS-DDSM | 0.8566 | 0.8438 +/- 0.0030 | 0.8377 to 0.8453 | 0.8566 |
| PetFinder | 0.4153 | 0.4299 +/- 0.0028 | 0.4267 to 0.4347 | 0.4253 |


The paper reports, for the same five seeds, a standard deviation of at most 0.0043 (Salary), none on CBIS-DDSM and a five-dataset mean of 0.5502 +/- 0.0021. Here the largest standard deviation is 0.0048 (Salary); the five-dataset mean of the seed means is 0.5475, with a mean standard deviation of 0.0029. With the constant image embedding of the paper in place of the encoded mammograms (0.8566 and no variance on CBIS-DDSM) these two numbers are 0.5500 and 0.0023.
The single-seed value of the paper's main table compared with the seed range: Cloth 0.6209 (above 0.6116 to 0.6169); Airbnb 0.3937 (above 0.3849 to 0.3910); Salary 0.4642 (within 0.4553 to 0.4702); PetFinder 0.4253 (below 0.4267 to 0.4347).

