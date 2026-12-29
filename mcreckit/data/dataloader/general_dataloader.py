"""Map explicitly labeled feedback to candidate histories and positive items."""

# @Time : 2024/10/24
# @Author : David Wang, Yong Zheng, Qin Ruan

import numpy as np
import torch
from recbole.data import FullSortEvalDataLoader, Interaction


class LabeledRankingEvalDataLoader(FullSortEvalDataLoader):
    """Build user histories and positive item lists from labeled interactions.

    A leave-one-out validation dataset retains all rows for rating and
    criterion predictors. Only its designated positive targets participate
    in ranking. A rating-only row is neither a target nor training history.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        sampler (Sampler): Evaluation sampler containing user histories.
        shuffle (bool): Request shuffling from the parent loader. Default is False.

    Raises:
        ValueError: A nonempty split has no evaluable users under the current policy.
    """


    def __init__(self, config, dataset, sampler, shuffle=False):

        """Initialize LabeledRankingEvalDataLoader with the arguments documented on the class."""
        self.cold_strategy = getattr(dataset, '_cold_evaluation_strategy', config.get('cold_start_strategy', 'warm_only'))
        super().__init__(config, dataset, sampler, shuffle=shuffle)
        self.label_field = config['RATING_FIELD']
        self.threshold = config['threshold'][self.label_field]
        targets = getattr(dataset, '_topn_validation_items', None)
        if self.label_field not in dataset.inter_feat and targets is not None:
            self.label_field = dataset.label_field
            self.threshold = 1

        # overwrite the assignment for self.uid2positive_item[uid], self.uid2items_num[uid], self.uid2history_item[uid]
        # with predefined threshold of label value as positive or negative label
        if not self.is_sequential:
            user_num = dataset.user_num
            self.uid_list = []
            self.uid2items_num = np.zeros(user_num, dtype=np.int64)  # DW: number of items for each user
            self.uid2positive_item = np.array([None] * user_num)
            self.uid2history_item = np.array([None] * user_num)

            dataset.sort(by=self.uid_field, ascending=True)
            last_uid = None
            positive_item = set()
            negative_item = set()

            # for each user, get used item in sampler: used item in both training and valid dataset
            uid2used_item = sampler.used_ids

            # iterate each pair of user id and item id in the dataset
            for uid, iid, rating in zip(dataset.inter_feat[self.uid_field].numpy(),
                                        dataset.inter_feat[self.iid_field].numpy(),
                                        dataset.inter_feat[self.label_field].numpy()):
                # for each user id, create a related positive item list based on used item for this user
                if uid != last_uid:
                    self._set_user_property(last_uid, uid2used_item[last_uid], positive_item)
                    self._remove_negative_item(last_uid, negative_item)
                    last_uid = uid
                    self.uid_list.append(uid)
                    positive_item = set()
                    negative_item = set()
                # Never promote a second, rating-only draw to a ranking target,
                # even if its rating reaches the threshold. Both types of
                # validation rows stay out of the FIT history for this user.
                relevant = rating >= self.threshold if targets is None else targets.get(uid) == iid
                if relevant:
                    positive_item.add(iid)  # add item id from valid/testing data set
                else:
                    negative_item.add(iid)
            # for last user id
            self._set_user_property(last_uid, uid2used_item[last_uid], positive_item)
            self._remove_negative_item(last_uid, negative_item)

            # find user id without positive or history items, and remove them from user id list
            uid_remove = []
            for uid in self.uid_list:
                if self.uid2positive_item[uid] is None or self.uid2history_item[uid] is None or \
                        len(self.uid2positive_item[uid]) == 0 or (
                        self.cold_strategy != 'mean_fallback' and len(self.uid2history_item[uid]) == 0):
                    uid_remove.append(uid)
            self.uid_list = list(set(self.uid_list) - set(uid_remove))

            # An empty placeholder split is allowed, but never change the meaning of a nonempty split.
            inter_num = dataset.inter_num if hasattr(dataset, 'inter_num') else len(dataset.inter_feat)
            if len(self.uid_list) == 0 and inter_num > 0:
                users = len(set(dataset.inter_feat[self.uid_field].numpy().tolist()))
                raise ValueError(
                    f'labeled split has no evaluable users with threshold positives and training history; '
                    f'interactions={inter_num}, users={users}, removed_users={len(uid_remove)}, '
                    f'rating_field={self.label_field}, threshold={self.threshold}; '
                    f'refusing all-positive fallback')

            self.uid_list = torch.tensor(self.uid_list, dtype=torch.int64)
            self.user_df = dataset.join(Interaction({self.uid_field: self.uid_list}))

    def _remove_negative_item(self, uid, negative_item):
        """Keep non-target items from the current split out of the exclusion history."""
        if not self.uid2history_item[uid] is None and len(negative_item) > 0:
            self.uid2history_item[uid] = torch.tensor(list(set(self.uid2history_item[uid].numpy()) - negative_item))
