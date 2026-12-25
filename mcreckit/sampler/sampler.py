"""Track each user's observed items across sampling phases."""

# @Time : 2024/10/24
# @Author : David Wang, Yong Zheng, Qin Ruan


import numpy as np
from recbole.sampler import Sampler


class MCSampler(Sampler):
    """Accumulate per-user item histories across ordered data phases.

    Args:
        phases (sequence): Ordered sampler phase names.
        datasets (sequence): Dataset partitions in phase order with training first.
        distribution (str): Sampling distribution such as uniform or popularity. Default is
            'uniform'.
        neg_sampling (dict or None): Negative-sampling options, or None when disabled. Default
            is None.
    """

    def __init__(self, phases, datasets, distribution='uniform', neg_sampling=None):
        """Initialize MCSampler with the arguments documented on the class."""
        self.neg_sampling = neg_sampling

        super(MCSampler, self).__init__(phases, datasets, distribution)

    def get_used_ids(self):
        """Build cumulative used-item sets in phase order.

        Returns:
            dict: Phase names mapped to arrays of item sets indexed by user ID.

        Raises:
            ValueError: Negative sampling is enabled and a user has interacted with every real item.
        """
        # this dictionary has used item id for each user in three dataset: training, evaluation and testing
        used_item_id = dict()

        # for each user, set up an empty set
        last = [set() for _ in range(self.user_num)]
        for phase, dataset in zip(self.phases, self.datasets):
            cur = np.array([set(s) for s in last])
            # for each user_id, find used item id
            for uid, iid in zip(dataset.inter_feat[self.uid_field].numpy(), dataset.inter_feat[self.iid_field].numpy()):
                cur[uid].add(iid)
            last = used_item_id[phase] = cur

        # check if testing set has all the items for some user
        if self.neg_sampling:
            for used_item_set in used_item_id[self.phases[-1]]:
                if len(used_item_set) + 1 == self.item_num:  # [pad] is a item.
                    raise ValueError(
                        'Some users have interacted with all items, '
                        'which we can not sample negative items for them. '
                        'Please set `user_inter_num_interval` to filter those users.'
                    )

        return used_item_id
