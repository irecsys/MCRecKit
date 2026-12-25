"""Test CV reproducibility in the release configuration."""

from recbole.utils import init_seed
from conftest import case
from mcreckit.data.utils import create_dataset


def test_repeatable_cv_partition():
    def partitions(seed):
        init_seed(seed, True)
        cfg = case('mct', config_dict={'seed': seed})
        return [[tuple(zip(part.inter_feat['user_id'].tolist(), part.inter_feat['item_id'].tolist()))
                 for part in fold] for fold in create_dataset(cfg).build()]
    assert partitions(11) == partitions(11)
    assert partitions(11) != partitions(12)
