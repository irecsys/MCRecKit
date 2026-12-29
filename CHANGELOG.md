# Change log

## 2.1.0 (12/29/2026)

### Added

- [Inner validation](docs/VALIDATION.md) now supports `positive_loo`, `rating_loo` and `positive_plus_rating` alongside `ratio`. Set `run.split.seed` to fix the folds independently of training. The two strategies that draw arbitrary ratings require `loo_cold_policy: redraw`.
- [config/eval.yaml](config/eval.yaml) now shows the shared default `valid_strategy: ratio`. Existing splits and cache keys are unchanged. Holdout and legacy CV ignore this inherited default.
- IndAE fits one autoencoder per criterion and shares one OverallRP network across users. Four top-N examples cover ITM, both OpenTable variants and Yahoo! Movies.
- [OpenTable (opentable2)](dataset/opentable2/README.md) adds 6,366 ratings and eight run files. It keeps the last row per user and restaurant in source order. The original `opentable` data and defaults are unchanged.
- `model.po_strategy` selects preference order alone (`k`) or preference order with efficiency refinement (`k_z`, the default).
- HybridRP accepts `model.component_overrides.<recipe>.<field>` in run overrides to configure each child recipe independently.
- Run overrides now support `train.interaction_batch_size.<name>` for custom datasets and `train.ae_user_batch_size.<name>` for IndAE.

### Fixed

- Custom datasets work again. Since 2.0.0, the training batch tables rejected names outside the three datasets bundled in 2.0.0. See [Add a dataset](docs/DATASETS.md).
- PreferenceOrderRanking now uses strict subset dominance, all criterion combinations and successive Pareto fronts. It handles fractional rating differences and gives the same ranks after reordering criteria.

### Documentation

- GlobalDetriment still maximizes the sum of positive leads over all other eligible candidates across criteria, following Zheng and Wang (IEEE SDS 2023), equations 5 and 6. The original Global Detriment of Garza-Fabre et al. (2009) minimizes summed deficits. The two conventions can select different winners. See the [worked example](docs/RANKING.md#globaldetriment-direction).

### Compatibility

- PreferenceOrderRanking results in 2.1.0 cannot be compared directly with results from 2.0.0 or earlier. Rerun comparisons using the same version and strategy, including when using it as a secondary method.

## 2.0.0 (12/25/2026)

The release keeps the nine public model classes, seven example families and three original datasets from 1.0.0.

### Fixes

- Clean missing criterion ratings and duplicate pairs before splitting. Isolate outer folds from validation and restore the selected component states.
- Apply warm-only evaluation, inclusive rating boundaries, stable item-ID tie breaking and raw-score ranking. Keep bounded predictions for rating errors.
- Normalize criterion scores independently of the evaluation batch. Correct Pareto methods and favour-relation grouping.
- CriteriaSort now ranks only the candidates that can be recommended (excluding padding, the user's history and cold items) for all sorting methods. FastNonDominatedSort without sub_sort keeps the same ranking; results of the other methods, and of FastNonDominatedSort with sub_sort, can differ from 1.0.0.
- Use explicit tensor regularization, initialized factors and SGD for MCTF. Reduce temporary device storage in OMOMany.
- Separate stage and fold checkpoints, validate checkpoint identity and prevent incomplete parent restoration. Spawn fold workers and isolate their logging.
- Compute CPU EpsilonDominance scores in blocks of 128 rows to reduce peak memory use and speed up ranking. The rank counts matched the original pairwise implementation byte for byte in the equivalence checks.
- Set `neg_sampling: null` explicitly in the Hybrid recipe so labeled runs do not try to draw negatives for users who have rated the entire catalog.

### Features

- Use one editable V2 run descriptor backed by shared defaults and dataset-specific model settings.
- Select from sixteen ranking methods, including relaxed dominance, and compose HybridRP from named recipes.
- Evaluate ratings with RMSE, MAE and optional per-user AUC. Preserve undefined AUC as NaN.
- Select all six OMOMany similarity and quantifier combinations, output activations and the general recommender for CriteriaRP.
- Publish a per-fold CSV after all folds succeed and record the run status.

### Incompatible changes

- `local_sort: true` now accepts only the five secondary methods that use grouped scores consistently on CPU and CUDA. See [the migration guide](MIGRATION.md#recheck-criteriasort-rankings) for the list and alternatives.
- Flat YAML, multiple input files, two-way training splits without validation and leave-one-out splitting are unsupported.
- MCTF accepts SGD only. Fitting separate criteria runs sequentially. Outer folds can still run in parallel.
- Old checkpoints and pretrained weights cannot be loaded directly. Direct CUDA kernel calls, graph traversal utilities and standalone device diagnostic scripts are retired.
- File names, metric semantics and validation rules changed. See [MIGRATION.md](MIGRATION.md) before comparing results.
