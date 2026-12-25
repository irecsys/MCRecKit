# Change log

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

### Known issues

PreferenceOrderRanking retains the behavior of 1.0.0. It compares leading
prefixes of the selected criteria, omits the last criterion and requires a
gap of at least one rating point. Items with scores (1, 1, 1) and (1, 1, 5)
tie. Moving the last column to the front gives (1, 1, 1) and (5, 1, 1),
and the second item wins. Ties are frequent and criterion order matters.

Using this method directly or as a secondary sorter emits a warning once
per process. Prefer FastNonDominatedSort or another method. A future
release will implement the original preference order definition.
