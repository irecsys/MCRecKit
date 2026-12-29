# Migrating MCRecKit configurations

## Moving from 2.0.0 to 2.1.0

Rerun any comparison that uses PreferenceOrderRanking, including as a secondary method. Scores from 2.0.0 or earlier are not directly comparable. Omit `model.po_strategy` for the default `k_z` refinement or set it to `k` for order alone. See [Preference order](docs/RANKING.md#preference-order).

Keep `opentable` for existing experiments. To use the cleaned [OpenTable variant](dataset/opentable2/README.md), select the matching `opentable2_*.yaml` run instead. The two variants retain different rows for repeated pairs. Do not combine their results.

To try IndAE, start with `config/run/itm_IndAE.yaml`. The criterion stage batches users. The default `ae_user_batch_size` mapping in `config/train.yaml` sets 32, 64 and 512 users for ITM, both OpenTable variants and Yahoo! Movies, respectively. OverallRP still batches interactions. The autoencoder recipe has its own `reg_weight` setting for linear weights.

## Moving from 1.0.0 to 2.0.0

**Results from the two versions cannot be compared directly.** Refit both sides of a comparison under the same split, cleaning, threshold and evaluation protocol.

## Choose one V2 file

Use `run_config.py [RUN] [--serial]`. Supply one run file. A space-separated list, several positional paths and the old flat files are rejected. Use the shared files for defaults and the run's `overrides` mapping for typed edits. Replace `itm` with `opentable` or `yahoo13` for the other original datasets, or with `opentable2` for the variant added in 2.1.0. To migrate a custom dataset from 1.0.0, register it in `config/data.yaml` and [set its batches and model options](docs/DATASETS.md).

| Previous input | Current input |
|---|---|
| `run/IndNeuMF.yaml` | `config/run/itm_IndNeuMF.yaml` |
| `run/MONeuMF.yaml` | `config/run/itm_MONeuMF.yaml` |
| `run/CriteriaSort.yaml` | `config/run/itm_CriteriaSort.yaml` |
| `run/CriteriaSort_Relaxed.yaml` | `config/run/itm_CriteriaSort_Relaxed.yaml` |
| `run/Hybrid.yaml` | `config/run/itm_Hybrid.yaml` |
| `run/MCTF.yaml` | `config/run/itm_MCTF.yaml` |
| `run/OMO.yaml` | `config/run/itm_OMO.yaml` |

Only the nine model classes listed in the README are public. Use `MCConfig(config_file_list=[path])` to load a run and `config_dict={"overrides": {"run.seed": 2024}}` for a typed Python override. Fields for device, evaluator type and metric direction are derived. Avoid multiple writers for one option. Each file documents its settings.

## Select a device

V2 defaults to `use_gpu: true` in `config/system.yaml`. It requests CUDA and falls back to the CPU with a notice when CUDA is unavailable. Set `use_gpu: false` to force CPU execution. To override this setting for one run, set `system.use_gpu` to `true` or `false` under the run file's `overrides` mapping.

Set the device in the run file or through `overrides` before constructing `MCConfig` because changing `config['use_gpu']` later does not update child configurations.

## Recheck your protocol

- Replace old thresholds such as `> 0` and `> 3` with an inclusive `threshold` mapping keyed by `rating`. ITM and OpenTable use >= 4. Yahoo! Movies uses >= 8.
- Use five user-wise folds and `inner_valid`. By default each user contributes `floor(n * 0.1)` validation rows from their `n` outer training rows. The optional [inner validation strategies](docs/VALIDATION.md) in 2.1.0 leave the outer CV protocol in place. Fit rows supply warm users and items. For holdout, set `run.split.type` to `holdout` and `run.split.ratios` to `[0.8, 0.1, 0.1]` in overrides. Two-way RS and leave-one-out LS are unsupported for training.
- Use labeled full-candidate ranking. Higher raw scores rank first. Ties use ascending internal item IDs. Select ranking runs by validation Recall@10. Rating components select by minimum RMSE. Rating metrics use range-limited predictions.
- To evaluate ratings, choose `rating_prediction` with RMSE and MAE. Optional AUC uses only users with both classes. Preserve NaN if no such users exist. Pure ranking recipes reject this task.
- Serial execution overrides parallel CV. Use `runtime.cv_parallel` and `runtime.num_processes` inside the run file for fold workers. Per-criterion threads are unsupported. Use the measured memory footprint to choose a fold count for concurrent execution.

### Recheck CriteriaSort rankings

All sorting methods now compare only eligible items for each user. Padding, that user's history for the current split and cold items under warm-only evaluation are excluded before ranking. This also applies to secondary and local sorting and to the overall-rating scores used for ranking. FastNonDominatedSort without `sub_sort` preserves the previous ranking. Recompute results for other methods and for FastNonDominatedSort with `sub_sort`, as their rankings can differ from 1.0.0.

If you use `FastNonDominatedSort` with `model.local_sort: true`, set `model.sub_sort` to `AverageRankRanking`, `BestRankRanking`, `CrowdingDistanceRanking`, `DistanceBestSolution` or `LayeringRanking`. These methods compare items within each user's tied primary scores on both CPU and CUDA. Other combinations with local sorting now fail when you load the configuration. To keep another supported secondary method, set `model.local_sort: false` under `overrides`. It will score all eligible items for each user together, which can change the order within a tie.

## Adapt model settings

Use SGD with zero optimizer weight decay and explicit `lambda_reg` for MCTF. The old Adam configuration is unsupported. OMOMany defaults to OS and many. See [Sorting options](docs/RANKING.md#sorting-options) for the other combinations and [Choosing scores and breaking ties](docs/RANKING.md#choosing-scores-and-breaking-ties) for configuration examples. OverallRatingRanking requires an OverallRP component. HybridRP accepts an ordered list of recipe names and one weight per entry. Cycles are invalid.

Set `output_activation` to linear, identity, relu, leakyrelu, sigmoid or softmax on MONeuMF or OverallRP. Linear and identity both preserve the input. The independent CriteriaRP recipe resolves `GENERAL_MODEL` through RecBole. NeuMF is the only tested general model.

Use the public ranking methods instead of calling device kernels or graph traversal helpers. The old device and torch diagnostic scripts are gone. The single-run command reports CPU fallback. Passing a diagnostic script name to the command gives migration guidance.

### Remove three unsupported settings

V2 does not expose the following keys in recipe files or per-run overrides. Remove them when converting a configuration.

| Previous key | Migration guidance |
|---|---|
| `sorting_weight` | The former inline blend of rating and sorting scores is unavailable. Choose a rating or sorting recipe. For a weighted combination of complete models, use HybridRP and its separate `ranking_weight` list. |
| `reg_weight` | There is no generic regularization override. Check the selected recipe's optimizer settings. MCTF uses explicit `lambda_reg`. Do not copy the old coefficient into a different penalty without checking its meaning. |
| `loss_decimal_place` | Training logs use the built-in loss precision. `metric_decimal_place` controls evaluation metrics only. |

## Locate outputs

The old dataset, YAML filename, time ID and date prefix has been replaced by the run stem and a unique run ID. Read `log/results/<stem>_<id>_results.csv` and `log/results/<stem>_<id>_config.yaml`. The CSV contains a zero-based fold column. Check `log/run_status/<id>.json` for the final status, resolved inputs and checksum. A failed run never publishes a partial results CSV.

Use `saved/` for model files and `log_tensorboard/` for optional event data. Old checkpoints and pretrained weights are incompatible. Train from scratch. Current leaf checkpoint files validate schema and model identity. Composite parents cannot resume a complete model from one leaf. MONeuMF branch transfer requires compatible metadata including vocabulary and field order.
