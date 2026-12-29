# OpenTable2: deduplicated OpenTable ratings

**Note:** [opentable2.inter](opentable2.inter) is a smaller, deduplicated
version of [OpenTable](../opentable/README.md). It keeps the **last row in
file order** for each user and restaurant. The file does not establish
which review was most recent.

Removing 13,171 rows leaves 6,366 unique pairs, still covering 1,309 user
IDs and 91 restaurants. The overall rating and the four criteria (food,
service, ambience and value) use the same 1 to 5 scale. The data rows
match [opentable_cleaned.csv](https://github.com/irecsys/RecData/blob/main/OpenTable/opentable_cleaned.csv)
in content and order. MCRecKit adds field types to the header.

The original `opentable` runs keep the first eligible row per pair during
default cleaning. For 1,397 pairs, at least one rating differs between
the first and last rows. Report the variant you used.

```sh
python run_config.py config/run/opentable2_IndAE.yaml --serial
```

Run the command from the MCRecKit repository root.

## Original data

- [Original OpenTable dataset on Kaggle](https://www.kaggle.com/datasets/irecsys/opentable-data-with-multi-criteria-ratings)
- [Original ratings in RecData (opentable.csv)](https://github.com/irecsys/RecData/blob/main/OpenTable/opentable.csv)
- [RecData special notes on user IDs and deduplication](https://github.com/irecsys/RecData/tree/main/OpenTable#special-notes)
- [IEEE DataPort dataset record](https://doi.org/10.21227/8avw-yk62) and [dataset BibTeX](../opentable/ReadMe.txt)

## Paper reference

Yong Zheng (2024). [OpenTable data with multi-criteria ratings](https://arxiv.org/abs/2501.03072).
arXiv:2501.03072.
