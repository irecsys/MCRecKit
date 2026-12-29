"""Fit a field autoencoder with user batches and explicit Adam settings."""
import torch

from mcreckit.data.dataloader.user_rating_dataloader import UserRatingTrainDataLoader
from mcreckit.trainer.trainer import Trainer


class AETrainer(Trainer):
    """Train one independent autoencoder on its current fold.

    Args:
        config (MCConfig): Adam parameters, field and user batch size.
        model (AE): Autoencoder for the selected criterion.
        built_datasets (list or None): Fold partitions. Default None.
        fold_id (int or None): Current outer fold index. Default None.
        caller (str or None): Parent model name for logging. Default None.

    Raises:
        ValueError: The learner or its required Adam settings are invalid.
    """
    def _build_optimizer(self, params):
        """Use the recipe-specific Adam parameters without changing other trainers."""
        if self.learner.lower() != 'adam':
            raise ValueError('AE supports the configured Adam optimizer only')
        for name in ('adam_eps', 'adam_betas', 'amsgrad'):
            if self.config[name] is None:
                raise ValueError(f'AE requires YAML optimizer parameter {name}')
        return torch.optim.Adam(params, lr=self.learning_rate, eps=self.config['adam_eps'],
                                betas=tuple(self.config['adam_betas']), weight_decay=self.weight_decay,
                                amsgrad=self.config['amsgrad'])

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Bind only the fit split before running the standard training loop.

        Args:
            train_data (DataLoader): Training rows, rebatched by user if necessary.
            valid_data (DataLoader or None): Optional validation interactions. Default None.
            verbose (bool): Log epochs. Default True.
            saved (bool): Save selected leaf checkpoints. Default True.
            show_progress (bool): Display progress. Default False.
            callback_fn (callable or None): Optional epoch callback. Default None.

        Returns:
            dict or None: Selected validation metrics, when available.

        Raises:
            ValueError: Training observations or user batch settings are invalid.
        """
        self.model.bind_training_data(train_data.dataset)
        if not isinstance(train_data, UserRatingTrainDataLoader):
            train_data = UserRatingTrainDataLoader(self.config, train_data.dataset, shuffle=True)
        return super().fit(train_data, valid_data, verbose=verbose, saved=saved,
                           show_progress=show_progress, callback_fn=callback_fn)
