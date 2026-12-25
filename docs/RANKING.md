# Ranking methods and tie-breaking

Use this guide to choose a ranking method and configure how CriteriaSort breaks ties.

## Sorting options

Set `model.sorting_algorithm` inside the run's `overrides` mapping. These names are case-sensitive.

| Method | Settings |
|---|---|
| FastNonDominatedSort | `error_margin` is nonnegative. Choose a different method as `sub_sort` to refine ties. See the local sorting limits below. |
| EpsilonDominance, KDominance | Set a nonnegative `epsilon` or `dominance_k`, respectively. |
| OverallRatingRanking | Supply `overall_model` with a complete OverallRP configuration including validation settings. |
| WeightedSumRanking | Set `criteria_weight` in dataset field order. The selected weights need positive total mass. |
| LayeringRanking | Set `fitness_functions` to a list of entries with `func` and `params`. Choose `lp_norm` with `p`, `pbi_norm` with `theta`, or `tchebycheff_norm`. Each requires positive `weight` values summing to one. |
| AverageRanking, AverageRankRanking, BestRankRanking, CrowdingDistanceRanking, MaximumRanking | See the score definitions below. |
| FavourRelationRanking, GlobalDetriment, ProfitGain, DistanceBestSolution | See the score definitions below. |
| PreferenceOrderRanking | Known issue, see [CHANGELOG.md](../CHANGELOG.md#known-issues). Prefer FastNonDominatedSort for new runs. |

Use `criteria_weights` for MONeuMF training loss coefficients. This is separate from the ranking weights. OMOMany accepts `similarity_type` OS or CRS and `owa_quantifier` most, least or many. Defaults are OS and many. Its pairwise user comparisons can take considerable memory and time on Yahoo! Movies.

## Choosing scores and breaking ties

Use one `overrides` mapping per run. The examples below are alternatives for `itm_CriteriaSort.yaml`. The data fields are `[app, data, ease]` in that order. The default uses all fields. To select a subset, provide a list of distinct criterion names in `model.sorting_label`.

```yaml
overrides:
  model.sorting_algorithm: FastNonDominatedSort
  model.error_margin: 0
  model.sub_sort: AverageRankRanking
  model.local_sort: true
```

The default primary method is `FastNonDominatedSort`. It counts dominated alternatives. The default margin is zero. A positive finite margin adds an absolute tolerance to both comparison directions. Identical vectors do not dominate each other. The default `sub_sort: null` leaves ties to the evaluator. A secondary method adds less than one to the integer count.

With `FastNonDominatedSort`, the default `local_sort: false` scores all of a user's eligible items together for the secondary ranking. Set `model.local_sort: true` to compare only items tied on that user's primary score. This requires `model.sub_sort` to be `AverageRankRanking`, `BestRankRanking`, `CrowdingDistanceRanking`, `DistanceBestSolution` or `LayeringRanking`. All other combinations with `local_sort: true` are rejected when the configuration loads.

| Goal | Method and effect |
|---|---|
| Combine actual ratings | `AverageRanking` uses the mean. `MaximumRanking` takes the highest rating. `WeightedSumRanking` normalizes chosen weights. `OverallRatingRanking` scores a separate overall predictor. |
| Combine rank positions | `AverageRankRanking` prefers a lower sum of descending competition ranks. `BestRankRanking` uses the best individual rank. |
| Compare alternatives | `FavourRelationRanking` ranks majority graph components. `GlobalDetriment` sums positive gains. `ProfitGain` subtracts the largest incoming gain from the largest outgoing gain. |
| Compare distances | `DistanceBestSolution` prefers points near the criterion maxima. `CrowdingDistanceRanking` favors separation from adjacent points. `LayeringRanking` selects successive fitness layers. |
| Relax dominance | `EpsilonDominance` multiplies a candidate by one plus epsilon before comparison, including equality. `KDominance` compares the fraction of unequal criteria won against `1 / (1 + dominance_k)`. |

Use finite, nonnegative numbers for `model.epsilon` and `model.dominance_k`. Each is required for its corresponding method. The relaxed example supplies `0.1` for epsilon. The following value for KDominance is an example.

```yaml
overrides:
  model.sorting_algorithm: KDominance
  model.dominance_k: 0.5
```

For a weighted sum, provide one finite, nonnegative coefficient per original field. The selected coefficients must have a positive sum. There is no implicit weight list.

```yaml
overrides:
  model.sorting_algorithm: WeightedSumRanking
  model.criteria_weight: [0.5, 0.3, 0.2]
```

Layering requires a nonempty list of fitness functions. Supply one finite positive weight per selected field with a sum of one. `lp_norm` takes a finite exponent `p >= 1`. `tchebycheff_norm` uses the largest weighted deviation and takes only weights. `pbi_norm` adds a perpendicular penalty with finite `theta > 0`.

```yaml
overrides:
  model.sorting_algorithm: LayeringRanking
  model.fitness_functions:
    - func: lp_norm
      params: {weight: [0.5, 0.3, 0.2], p: 2}
    - func: pbi_norm
      params: {weight: [0.5, 0.3, 0.2], theta: 1}
```
