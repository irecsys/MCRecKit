# OpenTable: original ratings

[opentable.inter](opentable.inter) contains all 19,537 original ratings from
1,309 user IDs for 91 restaurants. Each row includes an overall rating and
four criteria (food, service, ambience and value), all on a 1 to 5 scale.

A user ID can cover multiple reviewers. The source uses nicknames and
cities to identify users and shares an ID across anonymous reviews with
the default name. The same user and restaurant can therefore occur more
than once, sometimes with different ratings.

For compatibility with existing runs, `opentable` keeps the **first
eligible row** per pair during default cleaning. For the source's
last-row selection, use [opentable2](../opentable2/README.md).

```sh
python run_config.py config/run/opentable_IndAE.yaml --serial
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
