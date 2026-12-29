# Choosing validation rows

Each cross-validation fold starts with an outer training partition and a
separate test partition. With `protocol: inner_valid`, the sampler sets aside
validation rows from outer training. The remaining rows, called FIT here,
supply training observations, warm users and warm items. The sampler never
uses a test rating to choose a validation row.

## Choose a strategy

Let `n` be one user's row count in outer training **before either draw**.
A positive has an overall rating at or above the dataset's relevance
threshold. The bundled thresholds are 4 for ITM and both OpenTable variants
and 8 for Yahoo! Movies. Criterion ratings do not determine relevance.

| `run.split.valid_strategy` | Validation rows for rating and criterion prediction | Top-N validation targets | `run.split.loo_cold_policy` |
|---|---|---|---|
| `ratio` (default) | Randomly select `floor(n * valid_ratio)` rows. | All positives among those rows. | Omit this key. |
| `positive_loo` | One random positive if `n >= 2` and a positive is available. | The selected positive. | `keep` (default) or `redraw`. |
| `rating_loo` | One random row of any score if `n >= 2`. | The selected row only if positive. | Explicit `redraw` required. |
| `positive_plus_rating` | The positive draw plus one random remaining rating if the original `n >= 3`. | Only the first draw, even when the second is positive. | Explicit `redraw` required. |

A draw may be skipped if no candidate satisfies the policy. All four
strategies leave at least one FIT row for every user seen in outer training.
At the default `valid_ratio: 0.1`, `ratio` gives users with fewer than ten
rows no validation observations. It keeps the previous sampling behavior.
The fraction is only used by `ratio`.

## Recommended run for broader coverage

Save this file under `config/run/` as `itm_validation.yaml` to evaluate
ranking and select rating components on separate but overlapping domains.

```yaml
schema: MCRecKit.config.v2
config_root: ..
dataset: itm
model: CombRP_Ind_NeuMF
task: topn
split:
  seed: 314159
  valid_strategy: positive_plus_rating
  loo_cold_policy: redraw
```

From the project root, run `python run_config.py config/run/itm_validation.yaml --serial`.
Alternatively, add the following dotted keys to an existing run's `overrides`
mapping. They specify the same split as the example above.

```yaml
overrides:
  run.split.seed: 314159
  run.split.valid_strategy: positive_plus_rating
  run.split.loo_cold_policy: redraw
```

## Shared defaults and run overrides

[config/eval.yaml](../config/eval.yaml) sets `protocol.split.valid_strategy`
to `ratio`. Existing files that omit this key have the same behavior. A run's
`split` mapping overrides the shared defaults. Dotted `run.split.*` overrides
take precedence over the corresponding run fields.

The shared `ratio` default leaves holdout, predefined benchmark files and
`protocol: legacy` unchanged. Set an explicit strategy in a run file only
for CV with `protocol: inner_valid`. Inner leave-one-out sampling leaves
the outer test fold intact.

To use `rating_loo` or `positive_plus_rating` across all inner-validation
runs, change `valid_strategy` in the shared file and uncomment
`loo_cold_policy: redraw`. Remove that policy when switching back to `ratio`.
A policy set in the shared file also applies to runs that override only the
strategy. For mixed protocols, keep the shared defaults and set both options
in each run that needs them.

## Which rows each metric uses

- **Top-N selection.** Ranking metrics use the designated targets, with at
  most one per user for each leave-one-out strategy. Users without an
  eligible target do not contribute to the ranking metric. Under
  `positive_plus_rating` a second positive is still a rating-only row.
- **Rating and criterion selection.** Pointwise metrics and early stopping
  use every warm validation rating. This includes the criterion predictors
  in CombRP and CriteriaSort, the overall predictor in CombRP and the
  raw-rating selection step in MCTF. Under `positive_plus_rating` the
  first positive also contributes to these metrics. A user with no safe
  positive may still contribute an arbitrary rating if the original
  `n >= 3`. A user with `n = 2` cannot get a second draw.
- **Candidate history.** During validation, FIT supplies the user's
  history. A rating-only row is not added to that history. During final
  testing, history includes FIT and all validation rows. Final test labels
  are never filtered by the validation target assignment.

These rules apply independently when a run uses both types of metric.
The split does not change which metric a component optimizes. Selection
uses warm observations even if final evaluation allows a cold-start
fallback. An empty validation draw raises an error. A nonempty labeled
ranking split without an evaluable user also raises an error.

## Cold items and the second draw

`keep` accepts the first randomly ordered eligible positive, even if the
item disappears from FIT. Warm-only selection can then discard that row.

`redraw` counts item occurrences across the entire outer training partition,
including users who cannot supply validation rows. It visits eligible users
in a random order and takes the first eligible row whose item still has at
least two occurrences. The count decreases immediately. When no choice is
safe, that user's draw is skipped.

For `positive_plus_rating` the first pass is exactly `positive_loo` with
`redraw`. The second pass excludes every first draw, counts remaining items
again and debits them as it proceeds. A user cannot remove an item's last
FIT occurrence across the two passes, even with repeated items. This is a
greedy procedure and does not guarantee maximum user coverage. It prevents
new cold items due to validation sampling. It cannot make an item warm if
that item occurs only in the outer test partition.

## Seeds and cache reuse

`run.seed` controls model training. Set `run.split.seed` to an integer from
0 through 4294967293 to hold CV membership fixed while varying the training
seed. This leaves room for two outer split retries. An explicit split seed
controls random row ordering via a local CPU PyTorch generator and controls
the outer partitions. Omitting it preserves the previous behavior, including
the shared random shuffle and the existing ungrouped CV seed.

For zero-based fold `f`, the first inner draw uses a local NumPy
`RandomState` seeded with `(s + 1000003 * (f + 1)) % 2**32`. Here `s` is
the requested split seed or, if omitted, the run seed. An outer retry does
not change this inner seed. The second draw uses another local stream with
`(first_seed + 0x9E3779B9) % 2**32`. Leave-one-out draws order rows by
internal user ID and physical row ID before shuffling each user's choices.
Selected rows are returned by ascending internal user ID within each pass.

The user-wise CV cache includes the ordered data, the requested split seed,
the strategy and the effective cold policy. When a separate split seed or
a leave-one-out strategy is active, the reader replays the split. It checks
the membership and order of all three partitions and derives the ranking
targets from that replay. With no optional settings, the
existing cache key is unchanged. Writing `valid_strategy: ratio` alone is
equivalent to omitting it.

## Interpreting validation results

With one positive target per evaluated user, Recall@K is the hit rate at K.
A positive-only rating sample overrepresents high scores. Adding a second
arbitrary rating broadens coverage, but `positive_plus_rating` still favors
high scores because the first draw is positive. For a rating-focused
comparison, consider `rating_loo` and report its Top-N coverage separately.
Compare runs using the same data, split seed, strategy and cold policy.
