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
| PreferenceOrderRanking | Use `model.po_strategy` to choose `k` or `k_z` (default). See [Preference order](#preference-order). |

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

## Preference order

Use the following overrides in a CriteriaSort run to rank by preference order.

```yaml
overrides:
  model.sorting_algorithm: PreferenceOrderRanking
  model.po_strategy: k_z
```

The method follows di Pierro, Khu and Savi&#263; (2007), [An investigation on preference order ranking scheme for multiobjective evolutionary optimization](https://doi.org/10.1109/TEVC.2006.876362), IEEE Transactions on Evolutionary Computation 11(1), 17-45. Higher ratings are better here.

1. Compare only eligible items for the current user. One item dominates another on a subset of criteria if it matches or exceeds every selected rating and exceeds at least one.
2. Remove the nondominated items to form the first front. Repeat on the remaining items to obtain later fronts.
3. For each first-front item, find the smallest order `k_i` for which no first-front peer dominates it on any subset of that size. Let `K` be the smallest order in the front.
4. Strategy `k` assigns rank `k_i - K + 1`. With `k_z`, refine this rule only when at least two items have order `K` and `2 <= K < M`, where `M` counts criteria. For each such item count the subsets of size `K - 1` on which it remains nondominated among all first-front peers. Call this count `z_i` and its maximum `Z`. Rank those items by `Z - z_i + 1` and the remaining first-front items by `Z + k_i`.
5. Each subsequent front takes the next rank after the preceding front's worst rank. The score is the negative rank. Equal scores fall back to ascending item ID.

As a primary method, PreferenceOrderRanking accepts no `sub_sort`. As a secondary method under FastNonDominatedSort it evaluates the user's full eligible set, then contributes a fraction below one to the primary dominance count. Leave `local_sort` false. Set `model.po_strategy` only when using PreferenceOrderRanking.

```yaml
overrides:
  model.sorting_algorithm: FastNonDominatedSort
  model.sub_sort: PreferenceOrderRanking
  model.local_sort: false
  model.po_strategy: k
```

## GlobalDetriment direction

For each eligible candidate, add up its positive leads over every other eligible candidate across all criteria. Larger scores win. This follows equations 5 and 6 of Zheng and Wang (2023), [A Comparative Study of Preference Ordering Methods for Multi-Criteria Ranking](https://doi.org/10.1109/SDS57534.2023.00023), IEEE SDS. The original [Global Detriment of Garza-Fabre et al. (2009)](https://doi.org/10.1007/978-3-642-05258-3_56) sums deficits and prefers smaller totals.

With A = (5, 1), B = (3, 3) and C = (2, 2), total leads are 5, 4 and 1. MCRecKit selects A. Total deficits are 3, 2 and 5, so minimizing deficits selects B. The implementation is unchanged in 2.1.0.
