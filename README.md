# MCRecKit 2.1.0

MCRecKit trains and evaluates multi-criteria recommenders. An interaction has an overall rating and several criterion ratings. For instance, an OpenTable review rates food, service, ambience and value. Use a rating model to predict a score or a ranking model to recommend items.

[Migration guide](MIGRATION.md) | [Change log](CHANGELOG.md) | [API reference](apidocs/build/html/index.html) | [Paper](paper/paper_MCRecKit.pdf)

Open apidocs/build/html/index.html in a browser after cloning; GitHub shows the HTML source.

## Install and run

MCRecKit 2.1.0 supports only Python 3.9. It was tested on Linux x86-64. In the cloned repository, create and activate a fresh environment. Keep the source tree for the bundled recipes and datasets.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
```

First, install the same pip version for either environment. The pinned version supports Python 3.9 and handles package names consistently across indexes.

```bash
python -m pip install --index-url https://pypi.org/simple pip==26.0.1
```

Choose one lock file for this environment. To switch between CPU and CUDA builds, start with a fresh environment.

### CPU installation

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
```

### GPU installation

Use an NVIDIA GPU with a driver that supports CUDA 12.8. The CUDA lock pins the PyTorch build and its runtime dependencies.

```bash
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lock-cu128.txt
```

### Install MCRecKit

After installing the selected lock file, finish either setup from the repository root.

```bash
python -m pip install -e .
```

The top-level `use_gpu: true` in `config/system.yaml` requests CUDA by default. `gpu_id: 0` selects the first device. If CUDA is unavailable, the command prints a notice and uses the CPU. Set `use_gpu: false` to select the CPU explicitly.

To request CUDA for a single run even when the shared setting is false, add this mapping to a run file such as `config/run/itm_IndNeuMF.yaml`. If `overrides` already exists, add the dotted key to that mapping.

```yaml
overrides:
  system.use_gpu: true
```

### Run an example

```bash
python run_config.py config/run/itm_IndNeuMF.yaml --serial
```

Run the self-contained tests with the same environment.

```bash
python -m pytest -q -p no:cacheprovider tests
```

## Pick an example

Replace `itm` with `opentable`, `opentable2` or `yahoo13` in any run filename. There are 32 run files. Each one selects a single experiment.

| Example in `config/run/` | Components and purpose |
|---|---|
| `itm_IndNeuMF.yaml` | CombRP combines independent CriteriaRP estimates from NeuMF through OverallRP. |
| `itm_IndAE.yaml` | CombRP reconstructs each criterion from user rating vectors with an independent autoencoder and combines the predictions through OverallRP. |
| `itm_MONeuMF.yaml` | CombRP combines MONeuMF predictions through OverallRP. MONeuMF uses the JointRP interface for simultaneous prediction. |
| `itm_CriteriaSort.yaml` | CriteriaSort orders MONeuMF predictions by fast non-dominated sorting. |
| `itm_CriteriaSort_Relaxed.yaml` | CriteriaSort uses EpsilonDominance with epsilon 0.1. |
| `itm_Hybrid.yaml` | HybridRP combines CriteriaSort and the MONeuMF composition with weights 0.6 and 0.4. |
| `itm_MCTF.yaml` | MCTF estimates the overall rating and criterion ratings with tensor factorization. |
| `itm_OMO.yaml` | OMOMany fuses neighborhood similarity with ordered weighted aggregation. |

The nine model classes are available under `mcreckit.model.multi_criteria_recommender`. OverallRP, CriteriaRP and JointRP also provide reusable components. Set `GENERAL_MODEL` in the CriteriaRP configuration to the name of a RecBole model. Among RecBole models, only NeuMF has been tested. Other RecBole models may need a compatible prediction head and training interface.

IndAE adapts the per-criterion reconstruction stage of AE-MCCF. Each autoencoder learns from observed ratings only. A single OverallRP network combines criterion estimates for all users. AE-MCCF trains a separate aggregation network for each user. See the [IndAE recipe](config/models/CombRP_Ind_AE.yaml) for the source and settings. All four IndAE examples cover top-N ranking. Rating prediction with IndAE has not been validated in 2.1.0.

## Configure a run

The command syntax is `run_config.py [RUN] [--serial]`. The default file is `config/run/itm_MCTF.yaml`. The run file resolves `config_root` relative to its own directory. Edit the YAML directly to change a run.

| File | Controls |
|---|---|
| `config/system.yaml` | Seed, device, logging, parallel folds and CPU threads |
| `config/data.yaml` | Field names, bounds and inclusive thresholds |
| `config/eval.yaml` | Data split, validation metric for the full model, task metrics and evaluation batch size |
| `config/train.yaml` | Training batches, epoch limit, validation interval and patience |
| `config/models/*.yaml` | Six component recipes with per-dataset adjustments |
| `config/run/*.yaml` | Dataset, recipe and task, with optional per-run overrides |

Run overrides take precedence over dataset-specific settings. In CombRP, you can set a separate training schedule for each component. To predict ratings, copy `itm_IndNeuMF.yaml` alongside the original, set `task` to `rating_prediction` and add this block.

```yaml
# Request per-user AUC alongside the two default regression measures.
# Use dotted keys to change settings for this run. The default mapping is empty.
overrides:
  # Rating measures. Use RMSE and MAE with optional AUC. Default is [RMSE, MAE].
  eval.metrics: [RMSE, MAE, AUC]
```

IndNeuMF, MONeuMF and MCTF recipes support rating evaluation. Validation minimizes RMSE. AUC averages users with both positive and negative examples, giving each eligible user equal weight. When nobody qualifies, the software warns and records NaN. Ranking-only recipes reject rating evaluation.

See [docs/RANKING.md](docs/RANKING.md) for the sixteen ranking methods, their settings and tie-breaking options.

### Training overrides and metrics

For `itm_MONeuMF.yaml`, the example below changes the shared schedule and names both output activations. Use positive integers for the epoch and batch counts. To adjust just one CombRP stage, use `run.training.criteria_model` or `run.training.overall_model` in place of `run.training.shared`. Schedule overrides also accept nonnegative `stopping_step` and `eval_step`. Keep `eval_step` positive for validation-based selection.

```yaml
overrides:
  run.training.shared.epochs: 20
  run.training.shared.train_batch_size: 256
  model.criteria_model.output_activation: linear
  model.overall_model.output_activation: linear
```

MONeuMF and OverallRP use `linear` by default. `linear`, `identity` and null leave predictions unchanged. `relu` clips negative values to zero, `leakyrelu` keeps a negative slope, and `sigmoid` maps to the unit interval. `softmax` normalizes along dimension one. Avoid it for a single output because the result is always one. CriteriaRP uses a separate general predictor with an identity head.

For a single three-way split, use the following settings. The three positive numbers give relative weights for training, validation and testing. For cross-validation, `run.split.protocol: inner_valid` reserves validation rows inside each outer training fold. See [Evaluation protocol](#evaluation-protocol) for the four strategies. The older `run.split.protocol: legacy` setting skips this separate validation split.

```yaml
overrides:
  run.split.type: holdout
  run.split.ratios: [0.8, 0.1, 0.1]
```

Use `experiment.root_validation.metric` and `experiment.root_validation.direction` together for a ranking override. Keep the metric and its cutoff in the reported outputs. For example, add `experiment.root_validation.metric: NDCG@10` and `experiment.root_validation.direction: maximize` under `overrides`. The rating task requires `RMSE` and `minimize`.

- Recall measures the fraction of relevant items retrieved, Precision the fraction of returned items that are relevant, and NDCG rewards earlier hits. F1 is computed when both Recall and Precision are present.
- RecBole 1.0.1 also registers Hit for any hit, MRR for the first hit, MAP for precision at hits, GAUC for grouped discrimination, ItemCoverage for catalog reach, ShannonEntropy and GiniIndex for diversity or concentration, AveragePopularity for item frequency, and TailPercentage for long-tail exposure. These require suitable collector inputs. The supplied ranking examples exercise Recall, Precision and NDCG. Minimize AveragePopularity and GiniIndex if used for selection. Maximize the other registered ranking measures.
- Keep `mode: labeled` for the supplied tasks. Ranking evaluates eligible items across the catalog and uses the rating threshold to identify relevant items. Rating prediction evaluates observed user-item pairs. This release does not support sampled ranking evaluation (uniN or popN). MCTF requires `labeled` for validation during training.
- `cold_start_strategy: warm_only` excludes cold rows. `mean_fallback` uses training item means for cold users, user means for cold items and global means when both are cold. This requires observed rating statistics. Validation selection stays warm-only.

## Datasets

To use your own ratings, follow [Add a dataset](docs/DATASETS.md).

The three original datasets and their notes are unchanged from 1.0.0. Version 2.1.0 adds a second OpenTable variant. Counts describe the raw interaction files before cleaning. The criteria count excludes the overall rating.

| Dataset | Rows | Users | Items | Criteria | Rating range | Relevant | Training batch |
|---|---:|---:|---:|---|---|---|---:|
| [ITM-Rec](dataset/itm/ReadMe.txt) | 5,230 | 454 | 70 | 3 (app, data, ease) | 1 to 5 | >= 4 | 256 |
| [OpenTable](dataset/opentable/README.md) | 19,537 | 1,309 | 91 | 4 (food, service, ambience, value) | 1 to 5 | >= 4 | 512 |
| [OpenTable (opentable2)](dataset/opentable2/README.md) | 6,366 | 1,309 | 91 | 4 (food, service, ambience, value) | 1 to 5 | >= 4 | 512 |
| [Yahoo! Movies](dataset/yahoo13/ReadMe.txt) | 62,156 | 6,078 | 976 | 4 (rating1 through rating4) | 1 to 13 | >= 8 | 4,096 |

**Which OpenTable file should I use?** Keep `opentable` to reproduce the original runs. By default, MCRecKit keeps the first eligible row for each user and restaurant. Use `opentable2` for the [RecData cleaned version](https://github.com/irecsys/RecData/tree/main/OpenTable#special-notes), which keeps the last row in file order. Both have 6,366 distinct pairs, but the ratings differ for 1,397 pairs. Report the variant you used.

```sh
python run_config.py config/run/opentable2_IndAE.yaml --serial
```

## Evaluation protocol

By default, cleaning drops rows with missing criterion values and removes duplicate user-item pairs before five user-wise folds are formed. In each fold, `n` is a user's number of outer training rows before validation. [config/eval.yaml](config/eval.yaml) sets `protocol.split.valid_strategy` to `ratio`. At `valid_ratio: 0.1`, users with fewer than ten rows contribute no validation data. Warm-only evaluation requires users and items seen during fitting.

| `run.split.valid_strategy` | Rating and criterion validation | Top-N validation | `run.split.loo_cold_policy` |
|---|---|---|---|
| `ratio` (default) | Random `floor(n * valid_ratio)` rows | All selected positives | Omit |
| `positive_loo` | One positive if available and `n >= 2` | The same positive | `keep` (default) or `redraw` |
| `rating_loo` | One rating of any score if `n >= 2` | Only if positive | Explicit `redraw` required |
| `positive_plus_rating` | The positive draw plus one remaining rating of any score if the original `n >= 3` | Only the first draw | Explicit `redraw` required |

To increase validation coverage for one run, add the following block to its run file. Leave the shared default in place for other runs. The optional split seed fixes partitions independently of the training seed. Omit it to retain the original seeding behavior.

```yaml
split:
  seed: 314159
  valid_strategy: positive_plus_rating
  loo_cold_policy: redraw
```

`redraw` skips a choice if it would remove an item's last training row and tries another when possible. Rating and criterion selection use the union of both draws, so the sample still favors high scores. See [Validation strategies](docs/VALIDATION.md) for eligibility, random streams and limitations.

Trainable rating components minimize validation RMSE. The ranking task reports Recall, Precision, NDCG and F1 at 10, 20, 30, 40 and 50, with validation Recall@10 used to select the full model.

The labeled ranking protocol scores eligible candidates across the catalog. It sorts raw scores in descending order and breaks ties by ascending internal item ID. Rating errors use bounded predictions. Candidate scoring is chunked. Normalization for criterion ranking is independent of evaluation batches.

## Outputs and reproducibility

The current working directory receives `log/`, `saved/` and `log_tensorboard/`. Look under `log/results/` for the run configuration and one CSV row per fold. `log/run_status/` records progress and completion. The best-log index is under `log/best/`. Use `save_pth` to save checkpoints for individual model components or `use_tensorboard` to enable event files in serial mode.

The examples use seed 2024. Record the resolved inputs, package versions, hardware and execution mode for comparisons. Repeated CPU and GPU runs may differ because of kernels, floating-point reduction order and hardware. By default the examples request CUDA and fall back to the CPU with a notice. See [GPU installation](#gpu-installation) for device selection.

## Releases

| Release | Date |
|---|---|
| 2.1.0 | 12/29/2026 |
| 2.0.0 | 12/25/2026 |
| 1.0.0 | 11/24/2024 |

## References and citation

1. Yong Zheng, David Xuejun Wang and Qin Ruan. "MCRecKit: An Open-Source Library for Multi-Criteria Recommendations." WI-IAT, 2024.

```bibtex
@inproceedings{mcreckit,
  title={{MCR}ec{K}it: An Open-Source Library for Multi-Criteria Recommendations},
  author={Zheng, Yong and Wang, David Xuejun and Ruan, Qin},
  booktitle={2024 IEEE/WIC International Conference on Web Intelligence and Intelligent Agent Technology},
  year={2024},
  organization={IEEE}
}
```

MCRecKit is based on [RecBole 1.0.1](https://github.com/RUCAIBox/RecBole/tree/v1.0.1) (MIT). See the [project license](LICENSE).
