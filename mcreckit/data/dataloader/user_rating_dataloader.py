"""Batch distinct users who have observations in the active training split."""
import torch
from recbole.data import Interaction
from recbole.data.dataloader.abstract_dataloader import AbstractDataLoader


class UserRatingTrainDataLoader(AbstractDataLoader):
    """Yield each observed user once per training epoch.

    Args:
        config (MCConfig or dict): User and item fields, no negative sampling,
            and a positive train_batch_size in users.
        dataset (Dataset): Fit split with internal user and item IDs.
        sampler (Sampler or None): Optional framework sampler. Default None.
        shuffle (bool): Randomize user order each epoch. Default False.

    Raises:
        ValueError: No user has an observation, sampling is enabled or the batch
            size is invalid.
    """
    def __init__(self, config, dataset, sampler=None, shuffle=False):
        """Collect unique non-padding users with at least one real item."""
        self.uid_field = config['USER_ID_FIELD']
        users, items = dataset.inter_feat[self.uid_field], dataset.inter_feat[config['ITEM_ID_FIELD']]
        self.user_list = Interaction({self.uid_field: torch.unique(users[(users > 0) & (items > 0)])})
        if not len(self.user_list):
            raise ValueError('AE current training fold has no observed users')
        if config['train_neg_sample_args']['strategy'] != 'none':
            raise ValueError('UserRatingTrainDataLoader does not support negative sampling')
        super().__init__(config, dataset, sampler, shuffle)

    def _init_batch_size_and_step(self):
        """Set a positive integer step measured in users."""
        batch_size = self.config['train_batch_size']
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError('AE train_batch_size must be a positive number of users')
        self.step = batch_size
        self.set_batch_size(batch_size)

    @property
    def pr_end(self):
        """Return the exclusive end of the user sequence.

        Returns:
            int: Number of distinct users with fit observations.
        """
        return len(self.user_list)

    def _shuffle(self):
        """Randomize the user sequence in place."""
        self.user_list.shuffle()

    def _next_batch_data(self):
        """Slice the next group of user IDs, allowing a smaller last batch."""
        result = self.user_list[self.pr:self.pr + self.step]
        self.pr += self.step
        return result
