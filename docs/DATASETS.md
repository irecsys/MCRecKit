# Add a dataset

Use the same directory layout and configuration files as the bundled examples.
This walkthrough registers a copy of ITM as `itm_copy`. Run the commands from
the repository root after [installation](../README.md#install-and-run).
Replace the name, header and settings together when using your own ratings.

## 1. Prepare the interactions

```sh
mkdir -p dataset/itm_copy
cp dataset/itm/itm.inter dataset/itm_copy/itm_copy.inter
```

Use `dataset/<name>/<name>.inter`. Pick a single directory name, preferably
letters, digits and underscores. The first row declares the column names and
types. ITM uses these six fields in order, separated by commas.

| Position | Header field | Meaning |
| --- | --- | --- |
| 1 | `user_id:token` | User identifier |
| 2 | `item_id:token` | Item identifier |
| 3 | `rating:float` | Overall rating |
| 4 | `app:float` | First criterion |
| 5 | `data:float` | Second criterion |
| 6 | `ease:float` | Third criterion |

Use one interaction per row with stable user and item IDs, a finite overall
rating and numeric criteria on the same scale. By default, rows with missing
criteria are dropped first. For duplicate user-item pairs, the first remaining
row wins. Leave missing cells empty. A numeric zero is an observed value unless
listed in `criteria_missing_values`. The default warm-only evaluation requires
users and items with training observations. Include enough observations per
user for the inner split and enough relevant items for every evaluation fold.

## 2. Register the name and fields

Add the following entry **inside** `datasets` in `config/data.yaml`, alongside
`itm`. Indent the entire block by two spaces. Keep the existing entries.

```yaml
itm_copy:
  dataset: itm_copy
  field_separator: ','
  USER_ID_FIELD: user_id
  ITEM_ID_FIELD: item_id
  LABEL_FIELD: rating
  MULTI_LABEL_FIELD: [app, data, ease]
  RATING_RANGE: [1, 5]
  threshold: {rating: 4}
  load_col: null
```

| Field | What to set |
| --- | --- |
| `dataset` | The exact key, directory and file stem. |
| `field_separator` | The delimiter used in the file, such as `','` or `"\t"`. |
| `USER_ID_FIELD`, `ITEM_ID_FIELD` | Names of the two token columns, without their type suffixes. |
| `LABEL_FIELD` | Overall rating column. If it is not `rating`, set `RATING_FIELD` to the same name too. |
| `MULTI_LABEL_FIELD` | Ordered, nonempty list of distinct criterion names. Exclude the overall rating. Weights follow this order. |
| `RATING_RANGE` | Inclusive minimum and maximum of the scale, in increasing order. Used for rating bounds. |
| `threshold` | Map the overall column to the smallest relevant rating. A rating equal to the threshold counts as relevant. |
| `load_col` | `null` reads all columns. A selected-column mapping must include both IDs and all rating fields. |

Run overrides apply to the selected entry. For example, `data.threshold.rating: 5`
changes relevance for that run. Use `data.data_path` to point to a different
parent directory containing `<name>/<name>.inter`. A relative data path starts
at the process working directory. Register new names in `data.yaml` first.

## 3. Choose batches

Add `itm_copy: 256` under `interaction_batch_size` in `config/train.yaml`.
For IndAE, also add `itm_copy: 32` under `ae_user_batch_size`. Keep the other
keys. Alternatively, set these values in the run file.

```yaml
overrides:
  train.interaction_batch_size.itm_copy: 256
  train.ae_user_batch_size.itm_copy: 32
```

Every supplied name must appear in `data.yaml` and every value must be a
positive integer. Only the selected dataset needs an interaction entry.
Only IndAE requires the second entry. Its criterion networks batch users,
while OverallRP batches interactions.

Use fold 0 **FIT**, the training rows left after cleaning, the outer split and
removal of the inner validation rows. Divide each count by ten and choose the
power of two with the smallest **absolute** difference. If two powers are
equally close, choose the larger one. For example, round 6 to 8.

| Table | Count | ITM calculation |
| --- | --- | --- |
| `interaction_batch_size` | FIT rows | 3,447 / 10 = 344.7, nearest to 256 |
| `ae_user_batch_size` | Distinct users with at least one FIT row | 454 / 10 = 45.4, nearest to 32 |

For a new file, put a temporary positive interaction batch in the table,
save the MCTF run below with the new name, and count the rows without training.
Replace the temporary value before the actual run.

```python
from recbole.utils import init_seed
from mcreckit.config import MCConfig
from mcreckit.data.utils import create_dataset

config = MCConfig(config_file_list=["config/run/itm_copy_MCTF.yaml"])
init_seed(config["seed"], True)
fit = create_dataset(config).build()[0][0].inter_feat
print(len(fit), len(fit[config["USER_ID_FIELD"]].unique()))
```

## 4. Run a minimal example

After setting the interaction batch, save this as `config/run/itm_copy_MCTF.yaml`.
The `config_root` path is relative to the run file. The one-epoch limit keeps
the example short. Remove `training` to use the default training schedule.

```yaml
schema: MCRecKit.config.v2
config_root: ..
dataset: itm_copy
model: MCTF
task: topn
training:
  shared:
    epochs: 1
```

```sh
python run_config.py config/run/itm_copy_MCTF.yaml --serial
```

## 5. Use another recipe

Copy the corresponding ITM run and change `dataset`. Common recipe values
carry over. Dataset presets are not copied automatically. For a name without
a preset, add the following keys under the run's single `overrides` mapping.
Prefix each path with `model.`. Use the matching ITM preset in
`config/models/<recipe>.yaml` as a worked example. In particular, make the
weight decay choice explicit even when you want zero.

| Recipe | Required paths after `model.` |
| --- | --- |
| `CombRP_Ind_NeuMF` | `weight_decay`, `criteria_model.mlp_hidden_size`, `criteria_model.dropout_prob`, `criteria_model.weight_decay`, `overall_model.learning_rate`, `overall_model.weight_decay` |
| `CombRP_Ind_AE` | `weight_decay`, `criteria_model.encoder_hidden_size`, `overall_model.learning_rate`, `overall_model.weight_decay` |
| `CombRP_MONeuMF` | All six paths for `CombRP_Ind_NeuMF` plus `criteria_model.criteria_weights` |
| `CriteriaSort` and its relaxed example | `weight_decay`, `criteria_model.criteria_weights`, `criteria_model.mf_embedding_size`, `criteria_model.mlp_embedding_size`, `criteria_model.mlp_hidden_size`, `criteria_model.dropout_prob`, `criteria_model.weight_decay`, `criteria_model.learning_rate` |
| `HybridRP` | No extra root keys. Supply the paths for each child as described below. |
| `MCTF` | None. Use the shared SGD settings. |
| `OMOMany` | `k_neighbors`. Keep the one-pass `training.shared` block from the OMO example and set its `train_batch_size` to your interaction batch. |

Use positive integer layer widths and embedding dimensions, one criterion
weight per criterion, dropout in [0, 1), positive learning rates and
nonnegative weight decay. Use a positive neighbor count for OMOMany.
For the ITM copy, the IndAE model overrides are as follows.

```yaml
overrides:
  model.weight_decay: 0.00001
  model.criteria_model.encoder_hidden_size: [14, 9, 7, 6]
  model.overall_model.learning_rate: 0.001
  model.overall_model.weight_decay: 0.00001
```

For Hybrid, scope each path to the child's recipe name. This keeps the two
networks' widths and learning rates independent. The following block is
complete for the ITM copy and the default pair of children.

```yaml
overrides:
  model.component_overrides.CriteriaSort.weight_decay: 0.001
  model.component_overrides.CriteriaSort.criteria_model.criteria_weights: [1, 1, 1]
  model.component_overrides.CriteriaSort.criteria_model.mf_embedding_size: 16
  model.component_overrides.CriteriaSort.criteria_model.mlp_embedding_size: 16
  model.component_overrides.CriteriaSort.criteria_model.mlp_hidden_size: [64, 32]
  model.component_overrides.CriteriaSort.criteria_model.dropout_prob: 0.1
  model.component_overrides.CriteriaSort.criteria_model.weight_decay: 0.001
  model.component_overrides.CriteriaSort.criteria_model.learning_rate: 0.0005
  model.component_overrides.CombRP_MONeuMF.weight_decay: 0.001
  model.component_overrides.CombRP_MONeuMF.criteria_model.criteria_weights: [1, 1, 1]
  model.component_overrides.CombRP_MONeuMF.criteria_model.mlp_hidden_size: [256, 128, 64, 32]
  model.component_overrides.CombRP_MONeuMF.criteria_model.dropout_prob: 0.1
  model.component_overrides.CombRP_MONeuMF.criteria_model.weight_decay: 0.001
  model.component_overrides.CombRP_MONeuMF.overall_model.learning_rate: 0.001
  model.component_overrides.CombRP_MONeuMF.overall_model.weight_decay: 0.001
```

## Troubleshooting

- **Unknown dataset**. Check spelling in `data.yaml`, the run and both batch tables.
- **File not found**. Check the directory name, file stem, `.inter` suffix and data root.
- **Missing train setting**. Add the reported key in `train.yaml` or use the
  full `train.` path in `overrides`. A schedule edit alone cannot register a batch.
- **Missing recipe settings**. Put each reported dotted path in `overrides`.
  Replace the placeholder with a typed value. Keep the relaxed example's
  sorting options in the same mapping.
- **No validation samples or evaluable users**. Check the number of surviving
  interactions, available training history and threshold positives per fold.
