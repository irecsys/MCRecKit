"""Train, select, checkpoint and evaluate individual models and composite stages."""

# @Time   : 2022/01/19
# @Author : David Wang


import copy
import math
import os
from uuid import uuid4
from collections import defaultdict
from logging import getLogger
from time import time
from typing import Optional
import numpy as np
import torch
from recbole.utils import init_seed
from recbole.data import FullSortEvalDataLoader, Interaction
from mcreckit.final_ranking import ProtocolCollector as Collector
from mcreckit.evaluator import RatingEvaluator as Evaluator
from recbole.trainer import AbstractTrainer
from recbole.utils import EvaluatorType, set_color, get_gpu_usage, get_tensorboard, calculate_valid_score, early_stopping, dict2str
from torch import optim
from torch.optim.optimizer import Optimizer
from torch.nn.utils import clip_grad_norm_
from tqdm import tqdm

from mcreckit.config.configurator import MCConfig
from mcreckit.config.cv import uses_best_selection
from mcreckit.data.utils import create_samplers, get_dataloader
from mcreckit.utils import CustomColumn, get_trainer, MCModelType
from mcreckit.utils.logger import warn_criteria_parallel_disabled
from mcreckit.config.missing import validate_checkpoint_missing_policy
from mcreckit.config.cold_start import validate_checkpoint_cold_policy
from mcreckit.data.cold_views import selection_inputs
from mcreckit.cold_evaluation import protocol_evaluation, capture_selected_before_prediction
from mcreckit.cold_prediction import protocol_predict, candidate_coupled, prediction_scope
from mcreckit.divergence import DivergedError
from mcreckit.utils.checkpoint import checkpoint_path, checkpoint_run_id, ensure_checkpoint_dir
from mcreckit.utils.checkpoint_io import (CHECKPOINT_FORMAT, FORMAT_VERSION,
    load_safe_checkpoint, load_trusted_legacy_checkpoint, primitive_config, save_safe_checkpoint,
    same_prediction_state)
from mcreckit.utils.validation import rating_validation_errors

from mcreckit.model.ranking_utils import evaluation_candidates


class Trainer(AbstractTrainer):
    """Fit a predictor and keep the current state separate from the validation best.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence or None): Fold datasets in training, validation and test order.
            Default is None.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.

    Raises:
        ValueError: The configured training or validation policy is invalid.
    """

    def __init__(self, config, model, built_datasets=None, fold_id=None, caller=None):
        """Initialize Trainer with the arguments documented on the class."""
        super(Trainer, self).__init__(config, model)
        self.built_datasets = built_datasets

        self.logger = getLogger()
        self.tensorboard = None if config['use_tensorboard'] is False else get_tensorboard(self.logger)
        self.learner = config['learner']
        self.learning_rate = config['learning_rate']
        self.epochs = config['epochs']
        self.eval_step = min(config['eval_step'], self.epochs)
        self.stopping_step = config['stopping_step']
        self.early_stopping_enabled = config.get('early_stopping_enabled', True)
        if type(self.early_stopping_enabled) is not bool:
            raise ValueError('early_stopping_enabled must be bool')
        self.clip_grad_norm = config['clip_grad_norm']
        self.valid_metric = config['valid_metric'].lower()
        self.valid_metric_bigger = config['valid_metric_bigger']
        self._raw_overall_selection = config['model'] == 'MCTF'
        if self._raw_overall_selection:
            # Root config/evaluator retain RANKING for final VALID/TEST only.
            # Epoch selection is a separate overall-rating VALUE channel.
            self.valid_metric, self.valid_metric_bigger = 'rmse', False
        self.test_batch_size = config['eval_batch_size']
        self.gpu_available = torch.cuda.is_available() and config['use_gpu']
        self.device = config['device']
        self.checkpoint_dir = config['checkpoint_dir']
        ensure_checkpoint_dir(self.checkpoint_dir)
        self.fold_id = fold_id
        self.caller = caller
        self._checkpoint_run_id = checkpoint_run_id(config)
        self._checkpoint_instance_id = uuid4().hex
        self.saved_model_file = self.construct_saved_model_file()
        self.weight_decay = config['weight_decay']

        self.start_epoch = 0
        self.cur_step = 0
        self.best_valid_score = -np.inf if self.valid_metric_bigger else np.inf
        self.best_valid_result = None
        self.best_model_state = {}  # added by David Wang
        self._checkpoint_best_snapshot = None
        self.restore_cv_best = self.early_stopping_enabled and (
            config.get('early_stopping_enabled') is True or uses_best_selection(config))
        self.train_loss_dict = dict()
        self.optimizer: Optional[Optimizer] = None
        if not {'sub_models', 'criteria_model'}.intersection(set(config.final_config_dict)):
            self.optimizer = self._build_optimizer(self.model.parameters())
        self.eval_type = config['eval_type']
        self.valid_prediction = 'raw' if self._raw_overall_selection else config.get('valid_prediction', 'raw')
        if self.valid_prediction not in ('raw', 'clipped'):
            raise ValueError('valid_prediction must be raw or clipped')
        self._validation_prediction_batches = None
        self.last_validation_errors = None
        self.coverage_context = None
        self.cold_coverage = {}
        self._cold_selecting = False
        self._cold_evaluation_strategy = None
        self._cold_evaluation_depth = 0
        self._cold_checkpoint_prediction = None
        self._cold_fallback_counts = {'warm_warm': 0, 'cold_user_only': 0, 'cold_item_only': 0, 'cold_both': 0}
        self.eval_collector = Collector(config)
        self.evaluator = Evaluator(config)
        self.item_tensor = None
        self.tot_item_num = None

    def construct_saved_model_file(self, target=None, post_fix=None):
        """Build a filename scoped to this run, fold and trainer instance.

        Args:
            target (str or None): Optional criterion name for the checkpoint. Default is None.
            post_fix (str or None): Additional checkpoint filename suffix. Default is None.

        Returns:
            str: Checkpoint path including optional target and suffix.
        """
        return checkpoint_path(self.config, self.checkpoint_dir, self._checkpoint_run_id,
                               self.fold_id, self.caller, self._checkpoint_instance_id, target, post_fix)

    def _build_optimizer(self, params) -> Optimizer:
        """Create the configured optimizer for the supplied parameters."""
        if self.config['reg_weight'] and self.weight_decay and self.weight_decay * self.config['reg_weight'] > 0:
            self.logger.warning(
                'The parameters [weight_decay] and [reg_weight] are specified simultaneously, '
                'which may lead to double regularization.'
            )

        if self.learner.lower() == 'adam':
            optimizer = optim.Adam(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'sgd':
            optimizer = optim.SGD(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'adagrad':
            optimizer = optim.Adagrad(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'rmsprop':
            optimizer = optim.RMSprop(params, lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.learner.lower() == 'sparse_adam':
            optimizer = optim.SparseAdam(params, lr=self.learning_rate)
            if self.weight_decay > 0:
                self.logger.warning('Sparse Adam cannot argument received argument [{weight_decay}]')
        else:
            self.logger.warning('Received unrecognized optimizer, set default Adam optimizer')
            optimizer = optim.Adam(params, lr=self.learning_rate)
        return optimizer

    def _get_optimizer(self) -> Optimizer:
        """Require an initialized optimizer before updating the model."""
        if self.optimizer is None:
            raise RuntimeError('Optimizer is not initialized for this trainer.')
        return self.optimizer

    @staticmethod
    def _needs_input_graph(loss, interaction):
        """Check whether backward reaches a reusable input computation graph."""
        inputs = {value.grad_fn for value in interaction.interaction.values()
                  if value.grad_fn is not None}
        if not inputs:
            return False
        pending, seen = [loss.grad_fn], set()
        while pending:
            node = pending.pop()
            if node is None or node in seen:
                continue
            if node in inputs:
                return True
            seen.add(node)
            pending.extend(parent for parent, _ in node.next_functions)
        return False

    def _train_epoch(self, train_data, epoch_idx, loss_func=None, show_progress=False):
        """Optimize one pass over the training batches and accumulate losses."""
        # set the model to training mode: mode=True
        self.model.train()  # this train() method is the built in method of torch.nn model
        loss_func = loss_func or self.model.calculate_loss
        total_loss = None
        iter_data = (
            tqdm(  # tqdm is a package that show the progress of iteration
                train_data,
                total=len(train_data),
                ncols=100,
                desc=set_color(f"Train {epoch_idx:>5}", 'pink'),
            ) if show_progress else train_data
        )
        for batch_idx, interaction in enumerate(iter_data):
            interaction = interaction.to(self.device)
            optimizer = self._get_optimizer()
            optimizer.zero_grad()  # set all tensor gradient to zero
            losses = loss_func(interaction)  # calculate loss
            if isinstance(losses, tuple):  # if there are multiple losses, take a simple sum
                loss = sum(losses)
                loss_tuple = tuple(per_loss.item() for per_loss in losses)
                total_loss = loss_tuple if total_loss is None else tuple(map(sum, zip(total_loss, loss_tuple)))
            else:
                loss = losses
                total_loss = losses.item() if total_loss is None else total_loss + losses.item()
            self._check_nan(loss)
            loss.backward(retain_graph=self._needs_input_graph(loss, interaction))
            if self.clip_grad_norm:
                clip_grad_norm_(self.model.parameters(), **self.clip_grad_norm)
            optimizer.step()  # update model parameters
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))

        return total_loss

    def _valid_epoch(self, valid_data, show_progress=False):
        """Evaluate the selection metric after a training epoch."""
        if getattr(self, '_raw_overall_selection', False):
            return self._valid_overall_raw_epoch(valid_data)
        paired = self.eval_type == EvaluatorType.VALUE
        previous = self._validation_prediction_batches
        batches = {'raw': [], 'clipped': [], 'labels': []} if paired else None
        self._validation_prediction_batches = batches
        previous_selecting = self._cold_selecting
        self._cold_selecting = True
        try:
            valid_result, _ = self.evaluate(valid_data, load_best_model=False, show_progress=show_progress)
        finally:
            self._validation_prediction_batches = previous
            self._cold_selecting = previous_selecting
        if batches is not None:
            labels = torch.cat(batches['labels'])
            errors = {mode: rating_validation_errors(labels, torch.cat(batches[mode]), self.config)
                      for mode in ('raw', 'clipped')}
            self.last_validation_errors = dict(errors, selected=self.valid_prediction)
            self.logger.info(
                'Validation prediction: selected=%s, metric=%s; raw=%s; clipped=%s',
                self.valid_prediction, self.valid_metric, errors['raw'], errors['clipped'])
        valid_score = calculate_valid_score(valid_result, self.valid_metric)
        return valid_score, valid_result

    @torch.no_grad()
    def _valid_overall_raw_epoch(self, valid_data):
        """Compute raw validation errors on warm ratings without catalog expansion."""
        self.model.eval()
        interaction = valid_data.dataset.inter_feat
        field = self.config['RATING_FIELD']
        lower, upper = self.config['RATING_RANGE']
        count = 0
        sse_raw = sse_clipped = sae_raw = sae_clipped = 0.0
        with prediction_scope(self.coverage_context, 'warm_only'):
            for start in range(0, len(interaction), self.test_batch_size):
                batch = interaction[start:start+self.test_batch_size].to(self.device)
                raw = protocol_predict(self.model, batch, raw=True).reshape(-1)
                labels = batch[field].reshape(-1)
                if raw.shape != labels.shape:
                    raise ValueError('overall VALID predictions and labels must match')
                if not torch.isfinite(raw).all() or not torch.isfinite(labels).all():
                    raise DivergedError('nonfinite overall raw RMSE VALID prediction/label')
                error = raw.double() - labels.double()
                clipped_error = raw.clamp(lower, upper).double() - labels.double()
                count += raw.numel()
                sse_raw += error.square().sum().item()
                sse_clipped += clipped_error.square().sum().item()
                sae_raw += error.abs().sum().item()
                sae_clipped += clipped_error.abs().sum().item()
        if count == 0:
            raise ValueError('overall raw RMSE selection requires nonempty warm VALID')
        raw_rmse = math.sqrt(sse_raw / count)
        if not math.isfinite(raw_rmse):
            raise DivergedError('nonfinite overall raw RMSE VALID objective')
        errors = {'raw': {'rmse': raw_rmse, 'mae': sae_raw / count},
                  'clipped': {'rmse': math.sqrt(sse_clipped / count), 'mae': sae_clipped / count}}
        self.last_validation_errors = dict(errors, selected='raw')
        self.logger.info('Validation prediction: selected=raw, metric=rmse; raw=%s; clipped=%s',
                         errors['raw'], errors['clipped'])
        return raw_rmse, errors['raw']

    def _validation_predict(self, interaction, batch_size):
        """Select raw or clipped predictions from a single validation pass."""
        predict = getattr(self.model, 'predict_raw', self.model.predict)


        if batch_size <= self.test_batch_size:
            raw = protocol_predict(self.model, interaction.to(self.device), raw=True)
        else:
            raw = self._spilt_predict(interaction, batch_size, predict_fn=predict)
        lower, upper = self.config['RATING_RANGE']
        clipped = torch.clamp(raw, min=lower, max=upper)
        labels = interaction[self.config['LABEL_FIELD']]
        batches = self._validation_prediction_batches
        for name, tensor in (('raw', raw), ('clipped', clipped), ('labels', labels)):
            batches[name].append(tensor.detach().cpu().reshape(1) if tensor.ndim == 0
                                 else tensor.detach().cpu())
        return raw if self.valid_prediction == 'raw' else clipped

    def _checkpoint_identity(self):
        """Bind the saved state to the model class, stage and criterion."""
        cls = type(self.model)
        label = getattr(self.model, 'LABEL', self.config.get('LABEL_FIELD'))
        if isinstance(self, JointRPTrainer):
            # A multi-head leaf has no single criterion. Joint's temporary
            # CRITERIA_VECTOR collector field is not a semantic criterion ID.
            label = None
        return {'model_class': cls.__module__ + '.' + cls.__qualname__, 'model_name': cls.__name__,
                'criterion': label, 'stage': self.caller, 'run_id': self._checkpoint_run_id,
                'fold_id': self.fold_id}

    def _save_checkpoint(self, epoch, *, state_role, start_epoch=None):
        """Persist current training state and the separately selected best state."""
        current = {'epoch': epoch, 'start_epoch': epoch + 1 if start_epoch is None else start_epoch,
                   'cur_step': self.cur_step, 'best_valid_score': self.best_valid_score,
                   'state_dict': self.model.state_dict(), 'other_parameter': self.model.other_parameter(),
                   'optimizer': self._get_optimizer().state_dict()}
        best = copy.deepcopy(self._checkpoint_best_snapshot)
        self._validate_prediction_state(current)
        if best is not None:
            self._validate_prediction_state(best)
        if state_role == 'validation_best':
            if best is None or best['epoch'] != epoch:
                raise ValueError('validation_best writer requires the selected epoch snapshot')
            if any(not same_prediction_state(current[k], best[k])
                   for k in ('state_dict', 'other_parameter')):
                raise ValueError('validation_best current state differs from the selected snapshot')
            # The selection branch just captured these exact current values. Reuse
            # their payload/storage while retaining two explicit semantic roles.
            best['state_dict'] = current['state_dict']
            best['other_parameter'] = current['other_parameter']
        state = {'format': CHECKPOINT_FORMAT, 'format_version': FORMAT_VERSION,
                 'state_role': state_role, 'identity': self._checkpoint_identity(),
                 'config_snapshot': primitive_config(self.config.final_config_dict),
                 'current': current, 'best': best, 'best_selection_required': self.restore_cv_best,
                 'current_is_best': state_role == 'validation_best'}
        save_safe_checkpoint(state, self.saved_model_file)

    def _capture_cv_best(self, epoch):
        """Copy the selected prediction state without sharing live parameter storage."""
        self.best_model_state = copy.deepcopy({
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'other_parameter': self.model.other_parameter(),
        })
        if hasattr(self, 'criteria_results'):
            self.best_criteria_results = copy.deepcopy(self.criteria_results)
        self._checkpoint_best_snapshot = dict(self.best_model_state,
            best_valid_score=copy.deepcopy(self.best_valid_score),
            best_valid_result=copy.deepcopy(self.best_valid_result))
        if hasattr(self, 'best_criteria_results'):
            self._checkpoint_best_snapshot['criteria_results'] = copy.deepcopy(self.best_criteria_results)

    def _restore_cv_best(self):
        """Restore the selected snapshot when validation-based selection is active."""
        if not self.early_stopping_enabled:
            raise ValueError('early stopping disabled: validation-best restore is inactive')
        if not self.best_model_state or 'state_dict' not in self.best_model_state:
            raise ValueError('model-selection protocol produced no best validation state; '
                             'check validation samples, eval_step and finite metrics')
        self.model.load_state_dict(self.best_model_state['state_dict'])
        self.model.load_other_parameter(copy.deepcopy(self.best_model_state.get('other_parameter')))
        self._cold_checkpoint_prediction = None
        self.model.eval()
        self.logger.info(f'Restored inner-validation best state at epoch {self.best_model_state["epoch"]}')

    def _load_checkpoint_file(self, path):
        """Load a validated checkpoint with the expected model and criterion identity."""
        checkpoint = load_safe_checkpoint(path, map_location=self.device)
        expected, actual = self._checkpoint_identity(), checkpoint['identity']
        if actual['model_class'] != expected['model_class'] or actual['model_name'] != expected['model_name']:
            raise ValueError('Checkpoint model identity mismatch')
        if actual['criterion'] is not None and expected['criterion'] is not None and \
                actual['criterion'] != expected['criterion']:
            raise ValueError('Checkpoint criterion identity mismatch')
        validate_checkpoint_missing_policy(checkpoint, self.config)
        validate_checkpoint_cold_policy(checkpoint, self.config)
        self._validate_checkpoint_model_config(checkpoint)
        # run/fold/stage are provenance, not a new global identity/transfer policy.
        return checkpoint

    def _validate_checkpoint_model_config(self, checkpoint):
        """Check model-specific semantics before accepting saved predictions."""
        validate = getattr(self.model, 'validate_checkpoint_config', None)
        if validate is not None:
            validate(checkpoint.get('config_snapshot', checkpoint.get('legacy_config')))

    def _validate_prediction_state(self, state):
        # Model-specific completeness (CP-A5), before applying any model/optimizer
        # state. Other models retain their existing checkpoint contract.
        """Check any additional model state needed to reproduce predictions."""
        validate = getattr(self.model, 'validate_other_parameter', None)
        if validate is not None:
            validate(state['other_parameter'])

    def _load_prediction_state(self, current):
        """Restore learned parameters and auxiliary prediction state."""
        self._validate_prediction_state(current)
        self.model.load_state_dict(current['state_dict'])
        self.model.load_other_parameter(copy.deepcopy(current['other_parameter']))

    def _resume_loaded_checkpoint(self, checkpoint):
        """Restore optimizer progress and selection history from the current snapshot."""
        best = checkpoint['best']
        self._validate_prediction_state(checkpoint['current'])
        if best is not None:
            self._validate_prediction_state(best)
        if self.restore_cv_best and best is None:
            raise ValueError('Current/model state can be read, but the file lacks a provable historical best '
                             'snapshot required for this MCRecKit best-selection resume protocol')
        current = checkpoint['current']
        optimizer = self._get_optimizer()
        self._load_prediction_state(current)
        optimizer.load_state_dict(current['optimizer'])
        self.start_epoch, self.cur_step = current['start_epoch'], current['cur_step']
        self.best_valid_score = current['best_valid_score']
        self.best_model_state = {} if best is None else copy.deepcopy({k: best[k] for k in
            ('epoch', 'state_dict', 'other_parameter')})
        self._checkpoint_best_snapshot = copy.deepcopy(best)
        self.best_valid_result = None if best is None else copy.deepcopy(best['best_valid_result'])
        if best is not None and 'criteria_results' in best:
            self.best_criteria_results = copy.deepcopy(best['criteria_results'])
        self.logger.info('Resumed single-leaf current state at epoch %s; historical best %s; '
                         'RNG/sampler continuity is not restored', self.start_epoch,
                         None if best is None else best['epoch'])

    def resume_checkpoint(self, resume_file):
        """Restore single-model optimizer, counters and historical best without restoring sampler progress.

        Args:
            resume_file (str or Path): Snapshot used to restore a training session.

        Returns:
            None.

        Raises:
            CheckpointFormatError: The snapshot is invalid.
            ValueError: The identity or selection history is incompatible.
        """
        self._resume_loaded_checkpoint(self._load_checkpoint_file(str(resume_file)))

    def load_trusted_legacy_checkpoint(self, model_file):
        """Reject the previous checkpoint format before loading any weights.

        Args:
            model_file (str or Path): Checkpoint to use instead of the trainer's default file.

        Returns:
            None.

        Raises:
            CheckpointFormatError: Legacy files cannot be restored.
        """
        load_trusted_legacy_checkpoint(model_file)

    def resume_trusted_legacy_checkpoint(self, resume_file):
        """Reject the previous checkpoint format before loading any weights.

        Args:
            resume_file (str or Path): Snapshot used to restore a training session.

        Returns:
            None.

        Raises:
            CheckpointFormatError: Legacy files cannot be restored.
        """
        load_trusted_legacy_checkpoint(resume_file)

    def evaluate_trusted_legacy_checkpoint(self, eval_data, model_file, show_progress=False):
        """Reject the previous checkpoint format before loading any weights.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            model_file (str or Path): Checkpoint to use instead of the trainer's default file.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            None.

        Raises:
            CheckpointFormatError: Legacy files cannot be restored.
        """
        load_trusted_legacy_checkpoint(model_file)

    def _check_nan(self, loss):
        """Reject a training loss that is NaN."""
        if torch.isnan(loss):
            raise ValueError('Training loss is nan')

    def _generate_train_loss_output(self, epoch_idx, s_time, e_time, losses):
        """Format one epoch's timing and scalar or component losses."""
        des = self.config['loss_decimal_place'] or 4
        train_loss_output = (set_color('epoch %d training', 'green') + ' [' + set_color('time', 'blue') +
                             ': %.2fs, ') % (epoch_idx, e_time - s_time)
        if isinstance(losses, tuple):
            des = (set_color('train_loss%d', 'blue') + ': %.' + str(des) + 'f')
            train_loss_output += ', '.join(des % (idx + 1, loss) for idx, loss in enumerate(losses))
        else:
            des = '%.' + str(des) + 'f'
            train_loss_output += set_color('train loss', 'blue') + ': ' + des % losses
        return train_loss_output + ']'

    def _add_train_loss_to_tensorboard(self, epoch_idx, losses, tag='Loss/Train'):
        """Record loss values at the current epoch."""
        if self.tensorboard is None:
            return
        if isinstance(losses, tuple):
            for idx, loss in enumerate(losses):
                self.tensorboard.add_scalar(tag + str(idx), loss, epoch_idx)
        else:
            self.tensorboard.add_scalar(tag, losses, epoch_idx)

    def _add_hparam_to_tensorboard(self, best_valid_result):
        # base hparam
        """Write run settings and the selected metric to TensorBoard."""
        hparam_dict = {
            'learner': self.config['learner'],
            'learning_rate': self.config['learning_rate'],
            'train_batch_size': self.config['train_batch_size']
        }
        # unrecorded parameter
        unrecorded_parameter = {
            parameter
            for parameters in self.config.parameters.values() for parameter in parameters
        }.union({'model', 'dataset', 'config_files', 'device'})
        # other model-specific hparam
        hparam_dict.update({
            para: val
            for para, val in self.config.final_config_dict.items() if para not in unrecorded_parameter
        })
        for k in hparam_dict:
            if hparam_dict[k] is not None and not isinstance(hparam_dict[k], (bool, str, float, int)):
                hparam_dict[k] = str(hparam_dict[k])

        if self.tensorboard is not None:
            self.tensorboard.add_hparams(hparam_dict, {'hparam/best_valid_result': best_valid_result})

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Train for the configured epochs with optional validation selection.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is True.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict or None: Best validation metrics when available.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """

        train_data, valid_data = selection_inputs(self, train_data, valid_data)
        if not self.early_stopping_enabled:
            self.restore_cv_best = False
            self.best_model_state = {}
            self._checkpoint_best_snapshot = None
            self.best_valid_result = None
        if self.restore_cv_best and (self.eval_step <= 0 or not valid_data):
            raise ValueError('inner_valid CV / three-way holdout requires evaluable validation data and eval_step > 0')

        if saved and self.start_epoch >= self.epochs:
            self._save_checkpoint(-1, state_role='current', start_epoch=self.start_epoch)

        self.eval_collector.data_collect(train_data)

        for epoch_idx in range(self.start_epoch, self.epochs):
            # train
            training_start_time = time()
            train_loss = self._train_epoch(train_data, epoch_idx, show_progress=show_progress)

            if self.config['print_loss']:
                print(f'loss for epoch #{epoch_idx}: {train_loss}')

            self.train_loss_dict[epoch_idx] = sum(train_loss) if isinstance(train_loss, tuple) else train_loss
            training_end_time = time()
            train_loss_output = \
                self._generate_train_loss_output(epoch_idx, training_start_time, training_end_time, train_loss)
            if verbose:
                self.logger.info(train_loss_output)
            self._add_train_loss_to_tensorboard(epoch_idx, train_loss)

            # eval
            # training will go through each epoch
            if not self.early_stopping_enabled:
                # Final-state transport for composite callers, not a VALID best snapshot.
                self.best_model_state = {'epoch': epoch_idx, 'state_dict': self.model.state_dict(),
                                         'other_parameter': self.model.other_parameter(),
                                         'state_role': 'current/last'}
            if not self.early_stopping_enabled or self.eval_step <= 0 or not valid_data:
                if saved:
                    self._save_checkpoint(epoch_idx, state_role='current')
                    update_output = set_color('Saving current', 'blue') + ': %s' % self.saved_model_file
                    if verbose:
                        self.logger.info(update_output)
                continue

            """ David Wang: the training will be evaluated by valid_score based on config['valid_metric']
                for each evaluation (defined by config['eval_step']):
                    1) if valid_score is getting better, update best_valid_score, and set update_flag=True and save 
                        model parameters to file if save=True
                    2) if valid_score is not getting better, and number of such epoch >= config['stopping_step'], stop
                        training
            """
            if (epoch_idx + 1) % self.eval_step == 0:
                valid_start_time = time()
                valid_score, valid_result = self._valid_epoch(valid_data, show_progress=show_progress)

                if show_progress:
                    print(valid_score, valid_result)

                self.best_valid_score, self.cur_step, stop_flag, update_flag = early_stopping(
                    valid_score,
                    self.best_valid_score,
                    self.cur_step,
                    max_step=self.stopping_step,
                    bigger=self.valid_metric_bigger
                )

                if ('early_stopping_enabled' in self.config.final_config_dict
                        and not update_flag and self.cur_step >= self.stopping_step):
                    # Explicit API patience counts consecutive non-improving validations.
                    # Legacy absent-key paths retain RecBole's historical > comparison.
                    stop_flag = True

                valid_end_time = time()
                valid_score_output = (set_color("epoch %d evaluating", 'green') + " [" + set_color("time", 'blue')
                                      + ": %.2fs, " + set_color("valid_score", 'blue') + ": %f]") % \
                                     (epoch_idx, valid_end_time - valid_start_time, valid_score)
                valid_result_output = set_color('valid result', 'blue') + ': \n' + dict2str(valid_result)
                if verbose:
                    self.logger.info(valid_score_output)
                    self.logger.info(valid_result_output)
                if self.tensorboard is not None:
                    self.tensorboard.add_scalar('Vaild_score', valid_score, epoch_idx)

                if update_flag:
                    # Metadata and weights must describe the same selected epoch.
                    self.best_valid_result = valid_result
                    if saved or self.restore_cv_best:
                        self._capture_cv_best(epoch_idx)
                    if saved:
                        self._save_checkpoint(epoch_idx, state_role='validation_best')
                        update_output = set_color('Saving current best', 'blue') + ': %s' % self.saved_model_file
                        if verbose:
                            self.logger.info(update_output)
                    elif not self.restore_cv_best:
                        self.best_model_state['epoch'] = epoch_idx
                        self.best_model_state['state_dict'] = self.model.state_dict()

                if callback_fn:
                    callback_fn(epoch_idx, valid_score)

                if stop_flag:
                    self.logger.info('Early stopping at epoch %d', epoch_idx)
                    stop_output = 'Finished training, best eval result in epoch %d' % \
                                  (epoch_idx - self.cur_step * self.eval_step)
                    if verbose:
                        self.logger.info(stop_output)
                    break

        if self.early_stopping_enabled:
            self._add_hparam_to_tensorboard(self.best_valid_score)
        if self.restore_cv_best:


            self._restore_cv_best()
        return self.best_valid_result

    def _set_candidate_history(self, interaction, history_index):
        """Scope evaluator history to one prediction batch."""
        return evaluation_candidates(self.model, interaction, history_index)

    def _full_sort_batch_eval(self, batched_data):
        """Compute catalog scores and mask ineligible entries for one batch."""
        if getattr(self, 'coverage_context', None) is not None:
            return self._cold_full_sort_batch_eval(batched_data)
        interaction, history_index, positive_u, positive_i = batched_data
        # store history info in dict, key = userid, value = a list of rated items
        history = defaultdict(list)
        row_idx, col_idx = history_index
        for user, item in zip(row_idx, col_idx):
            history[user].append(item)
        self.model.setHistory(history)
        with self._set_candidate_history(interaction, history_index):
            try:
                # Note: interaction without item ids
                scores = self.model.full_sort_predict(interaction.to(self.device))
            except NotImplementedError:
                inter_len = len(interaction)
                new_inter = interaction.to(self.device).repeat_interleave(self.tot_item_num)
                batch_size = len(new_inter)
                new_inter.update(self.item_tensor.repeat(inter_len))


                if batch_size <= self.test_batch_size:
                    scores = protocol_predict(self.model, new_inter, ranking=True)
                else:
                    scores = self._spilt_predict(new_inter, batch_size, ranking=True)
        # set score to -np.inf for item index = 0 and user items in history, not in current validation dataset
        scores = scores.view(-1, self.tot_item_num)
        scores[:, 0] = -np.inf
        if history_index is not None:
            row_idx, col_idx = history_index
            scores[row_idx.long(), col_idx.long()] = -np.inf
        return interaction, scores, positive_u, positive_i

    def _neg_sample_batch_eval(self, batched_data):
        """Collect scores and label indices for a sampled or labeled batch."""
        capture_selected_before_prediction(self)
        interaction, row_idx, positive_u, positive_i = batched_data
        if getattr(self, 'coverage_context', None) is not None and self._cold_evaluation_strategy == 'warm_only':
            keep = self.coverage_context.warm_mask(interaction)
            interaction = interaction[keep]
            if row_idx is not None:
                row_idx = row_idx[keep]
        # interaction: contain both positive and negative data
        # row_idx: user id index for interaction data, same as in positive_u
        # positive_u: positive user id
        # positive_i: positive item id
        batch_size = interaction.length
        if self._validation_prediction_batches is not None:
            origin_scores = self._validation_predict(interaction, batch_size)
        elif batch_size <= self.test_batch_size:
            origin_scores = protocol_predict(self.model, interaction.to(self.device),
                                             ranking=self.config['eval_type'] == EvaluatorType.RANKING)
        else:
            origin_scores = self._spilt_predict(interaction, batch_size,
                                              ranking=self.config['eval_type'] == EvaluatorType.RANKING)

        if self.config['eval_type'] == EvaluatorType.VALUE:
            return interaction, origin_scores, positive_u, positive_i
        elif self.config['eval_type'] == EvaluatorType.RANKING:
            # if evaluation type is ranking, positive_u in data loader must be created
            if origin_scores.ndim > 1:
                if not isinstance(self, JointRPTrainer):
                    raise ValueError('final pair ranking requires an identified scalar output')
                origin_scores = origin_scores[:, self.overall_label_idx]
            if not torch.isfinite(origin_scores).all():
                raise ValueError('effective pair ranking scores must be finite')
            col_idx = interaction[self.config['ITEM_ID_FIELD']]
            batch_user_num = positive_u[-1] + 1  # DW: max possible number of positive users
            scores = torch.full((batch_user_num, self.tot_item_num), -np.inf,
                                dtype=origin_scores.dtype, device=self.device)
            # scores[row_idx, col_idx] = origin_scores
            scores[row_idx.long(), col_idx.long()] = origin_scores  # DW: assign predicted score to each user item pair
            return interaction, scores, positive_u, positive_i

    def _cold_full_sort_batch_eval(self, batched_data):
        """Evaluate catalog candidates under the active fold coverage policy."""
        capture_selected_before_prediction(self)
        interaction, history_index, positive_u, positive_i = batched_data
        context = self.coverage_context
        strategy = self._cold_evaluation_strategy or 'warm_only'
        history = defaultdict(list)
        if history_index is not None:
            row_idx, col_idx = history_index
            for row, item in zip(row_idx, col_idx):
                history[row].append(item)
        self.model.setHistory(history)
        items = torch.arange(self.tot_item_num, device=self.device)
        if strategy == 'warm_only':
            # Keep the native padding position only as an excluded placeholder.
            allowed = torch.as_tensor(context.item_seen.copy(), device=self.device)
            allowed[0] = True
            items = items[allowed]
        pairs = interaction.to(self.device).repeat_interleave(len(items))
        pairs.update(self.item_tensor[items].repeat(len(interaction)))
        # Scope history by actual user IDs even for expanded/subset pair batches.
        with self._set_candidate_history(interaction, history_index):


            if len(pairs) <= self.test_batch_size or candidate_coupled(self.model):
                prediction = protocol_predict(self.model, pairs, ranking=True)
            else:
                prediction = self._spilt_predict(pairs, len(pairs), ranking=True)
        if prediction.ndim > 1:
            if not isinstance(self, JointRPTrainer):
                raise ValueError('final ranking root must identify an overall scalar output')
            prediction = prediction[:, self.overall_label_idx]
        scores = torch.full((len(interaction), self.tot_item_num), -float('inf'),
                            dtype=prediction.dtype, device=prediction.device)
        scores[:, items] = prediction.reshape(len(interaction), len(items))
        eligible = torch.zeros_like(scores, dtype=torch.bool)
        eligible[:, items] = True
        eligible[:, 0] = False
        if history_index is not None:
            eligible[history_index[0].long(), history_index[1].long()] = False
        if not torch.isfinite(scores[eligible]).all():
            raise ValueError('effective final ranking candidate scores must be finite')
        scores[~eligible] = -float('inf')
        if not self._cold_selecting:
            valid = eligible[:, items].reshape(-1).detach().cpu().numpy()
            for key, mask in zip(self._cold_fallback_counts, context.categories(pairs)):
                self._cold_fallback_counts[key] += int((mask & valid).sum())
        return interaction, scores, positive_u, positive_i

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate the fitted model with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """
        if not eval_data:
            return

        checkpoint_epoch = None
        if not self.early_stopping_enabled and model_file is None:
            load_best_model = False
        if self.restore_cv_best and load_best_model and model_file is None:
            self._restore_cv_best()
            load_best_model = False

        if load_best_model:
            if model_file:
                checkpoint_file = model_file
            else:
                checkpoint_file = self.saved_model_file  # use saved the model of the trainer object

            max_retries = 10
            retry_wait_seconds = 3
            checkpoint = None
            last_error = None
            for _ in range(max_retries):
                try:
                    checkpoint = self._load_checkpoint_file(checkpoint_file)
                    break
                except (FileNotFoundError, PermissionError, OSError, RuntimeError) as e:
                    last_error = e
                    from time import sleep
                    sleep(retry_wait_seconds)

            if checkpoint is None:
                raise RuntimeError(f'Failed to load checkpoint after {max_retries} retries: {checkpoint_file}') from last_error

            self._load_prediction_state(checkpoint['current'])
            checkpoint_epoch = checkpoint['current']['epoch']
            self._cold_checkpoint_prediction = {'epoch': checkpoint_epoch,
                                                'state_role': checkpoint.get('state_role', 'unknown_legacy')}
            message_output = 'Loading model structure and parameters from {}'.format(checkpoint_file)
            self.logger.info(message_output)

        self.model.eval()

        if isinstance(eval_data, FullSortEvalDataLoader):
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                # get item feature name such as: movie_id
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        else:
            eval_func = self._neg_sample_batch_eval

        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.tot_item_num = eval_data.dataset.item_num  # get total item number in evaluation data

        iter_data = (
            tqdm(
                eval_data,
                total=len(eval_data),
                ncols=100,
                desc=set_color("Evaluate   ", 'pink'),
            ) if show_progress else eval_data
        )

        for batch_idx, batched_data in enumerate(iter_data):
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))
            if self.config.get('rating_prediction') and self.config['eval_type'] == EvaluatorType.VALUE:
                auc = self.evaluator.metric_class.get('auc')
                if auc is not None and 'auc' in self.evaluator.metrics:
                    auc.users.append(interaction[self.config['USER_ID_FIELD']].detach().cpu().numpy().reshape(-1))
            self.eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)

        self.eval_collector.model_collect(self.model)
        struct = self.eval_collector.get_data_struct()  # DW: recbole.evaluator.collector.DataStruct type
        result = self.evaluator.evaluate(struct)

        if checkpoint_epoch is not None:
            best_epoch_id = checkpoint_epoch
        elif 'epoch' in self.best_model_state:
            best_epoch_id = self.best_model_state['epoch']
        else:
            best_epoch_id = 0

        return result, best_epoch_id

    def _spilt_predict(self, interaction, batch_size, predict_fn=None, ranking=False):
        """Evaluate chunks of interaction rows in their original order."""
        if candidate_coupled(self.model):
            # Native rank/normalization must see the whole candidate population.
            return protocol_predict(self.model, interaction.to(self.device), raw=predict_fn is not None, ranking=ranking)
        spilt_interaction = dict()
        for key, tensor in interaction.interaction.items():
            spilt_interaction[key] = tensor.split(self.test_batch_size, dim=0)
        num_block = (batch_size + self.test_batch_size - 1) // self.test_batch_size
        result_list = []
        for i in range(num_block):
            current_interaction = dict()
            for key, spilt_tensor in spilt_interaction.items():
                current_interaction[key] = spilt_tensor[i]
            if predict_fn is None:
                result = protocol_predict(self.model, Interaction(current_interaction).to(self.device), ranking=ranking)
            else:
                result = protocol_predict(self.model, Interaction(current_interaction).to(self.device), raw=True)
            if len(result.shape) == 0:
                result = result.unsqueeze(0)
            result_list.append(result)
        return torch.cat(result_list, dim=0)


class MultiCriteriaTrainer(Trainer):
    """Extend training with ordered vectors of criterion targets.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence or None): Fold datasets in training, validation and test order.
            Default is None.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.
    """

    def __init__(self, config, model, built_datasets=None, fold_id=None, caller=None):
        """Initialize MultiCriteriaTrainer with the arguments documented on the class."""
        super(MultiCriteriaTrainer, self).__init__(config, model, built_datasets, fold_id=fold_id, caller=caller)

        self.label_fields = config['MULTI_LABEL_FIELD']
        self.criteria_vector_name = CustomColumn.CRITERIA_VECTOR.name

        self.criteria_results = None
        self.fold_id = fold_id
        self.caller = caller

        self.max_rating_value = config['RATING_RANGE'][1]
        self.min_rating_value = config['RATING_RANGE'][0]

        if config['model'] == 'MCTF':
            if not hasattr(self, 'optimizer') or self.optimizer is None:
                    self.optimizer = self._build_optimizer(self.model.parameters())

    def construct_criteria_tensor(self, data_loader):
        """Stack criterion targets in configured field order.

        Args:
            data_loader (DataLoader): Loader containing the ordered rating fields.

        Returns:
            torch.Tensor: Matrix of shape (interactions, criteria).
        """

        # collect criteria rating tensor
        rating_tensor_list = ()
        for label in self.label_fields:
            rating_tensor_list = rating_tensor_list + (data_loader.dataset.inter_feat.interaction[label],)

        return torch.stack(rating_tensor_list, dim=1)


class _CompositeCheckpointGuard:
    """Block partial restoration of a multi-stage parent model."""

    def _reject_parent_checkpoint(self):
        """Require child-level checkpoint handling for composite predictors."""
        raise NotImplementedError(
            f'{type(self).__name__}: complete composite parent checkpoint restore/resume '
            'is not supported. Child/leaf checkpoint APIs remain supported; normal '
            'training and in-memory best/bank workflows are unaffected. See MIGRATION.md.')

    def resume_checkpoint(self, resume_file):
        """Reject parent-level restoration of a composite checkpoint."""
        self._reject_parent_checkpoint()

    def load_trusted_legacy_checkpoint(self, model_file):
        """Reject parent-level restoration of a composite checkpoint."""
        self._reject_parent_checkpoint()

    def resume_trusted_legacy_checkpoint(self, resume_file):
        """Reject parent-level restoration of a composite checkpoint."""
        self._reject_parent_checkpoint()

    def evaluate_trusted_legacy_checkpoint(self, eval_data, model_file, show_progress=False):
        """Reject parent-level restoration of a composite checkpoint."""
        self._reject_parent_checkpoint()


class CriteriaRPTrainer(_CompositeCheckpointGuard, MultiCriteriaTrainer):
    """Fit individual criterion predictors in field order.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence or None): Fold datasets in training, validation and test order.
            Default is None.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.
    """

    def parallel_fit(self, *args, **kwargs):
        """Reject the retired parallel criterion training interface.

        Args:
            args (tuple): Former arguments accepted only to report the unsupported call.
            kwargs (dict): Former arguments accepted only to report the unsupported call.

        Returns:
            None: This call always raises.

        Raises:
            NotImplementedError: Use serial fitting instead.
        """
        raise NotImplementedError('Use serial criterion fitting. See MIGRATION.md.')

    def process_fit(self, *args, **kwargs):
        """Reject the retired parallel criterion training interface.

        Args:
            args (tuple): Former arguments accepted only to report the unsupported call.
            kwargs (dict): Former arguments accepted only to report the unsupported call.

        Returns:
            None: This call always raises.

        Raises:
            NotImplementedError: Use serial fitting instead.
        """
        raise NotImplementedError('Use serial criterion fitting. See MIGRATION.md.')

    def __init__(self, config, model, built_datasets=None, fold_id=None, caller=None):
        """Initialize CriteriaRPTrainer with the arguments documented on the class."""
        super(CriteriaRPTrainer, self).__init__(config, model, built_datasets, fold_id, caller)

        self.model = model
        self.config = config

        # create general model trainer
        self.general_trainer = {}

        self.trained_model_weights = {}
        self.best_model_state['epoch'] = {}

        self.general_model = {}
        for label in self.label_fields:
            self.general_model[label] = copy.deepcopy(model.general_model)
            self.general_model[label].LABEL = label

    def fit(self, train_data, valid_data=None, verbose=False, saved=True, show_progress=False, callback_fn=None):
        """Fit predictors sequentially and retain per-criterion state.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is False.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict: Training results by criterion.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """
        train_data, valid_data = selection_inputs(self, train_data, valid_data)
        if self.config['parallel']:
            warn_criteria_parallel_disabled(self.logger)
        print('Run serial model training for each criteria ...')
        return self.serial_fit(train_data=train_data, valid_data=valid_data, verbose=verbose, saved=saved,
                               show_progress=show_progress)

    def serial_fit(self, train_data, valid_data=None, verbose=False, saved=True, show_progress=False, callback_fn=None):
        """Fit predictors sequentially and retain per-criterion state.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is False.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict: Training results by criterion.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """

        # training for each criteria label
        best_result_criteria = {}
        for label in self.label_fields:
            if show_progress:
                print(f'\nTraining label: {label}')

            # change training label
            train_data.dataset.label_field = label
            train_data.label_field = label
            valid_data.dataset.label_field = label
            valid_data.label_field = label

            # get config with label
            general_config = copy.deepcopy(self.config)
            general_config['LABEL_FIELD'] = label

            # re set model parameter

            # create trainer object
            general_trainer = get_trainer(self.model.general_model.type, self.model.general_model_name) \
                (general_config, self.general_model[label], fold_id=self.fold_id, caller=self.config['model'])

            # update saved model file name
            general_trainer.saved_model_file = self.construct_saved_model_file(target=self.model.general_model_name,
                                                                               post_fix=label)

            # append to general training list
            self.general_trainer[label] = general_trainer

            # train model
            best_valid_result = \
                general_trainer.fit(train_data, valid_data, verbose=verbose, saved=saved, show_progress=show_progress)
            best_result_criteria[label] = best_valid_result

            # save best trained weights
            if general_trainer.best_model_state:
                self.trained_model_weights[label] = general_trainer.best_model_state['state_dict']
                best_epoch_id = general_trainer.best_model_state['epoch']
            else:
                self.trained_model_weights[label] = self.general_model[label].state_dict()
                best_epoch_id = 0

            # update best
            self.best_model_state['epoch'].update({label: best_epoch_id})

            if show_progress:
                print(f'Best validation score (at epoch #{best_epoch_id}) for {label}:')
                print(best_valid_result)

        self.model.trained_weights = self.trained_model_weights
        if self.model.general_model_name == 'AE':
            self.model.trained_histories = {
                label: copy.deepcopy(model.other_parameter())
                for label, model in self.general_model.items()
            }


        return best_result_criteria

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate each selected criterion predictor with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """
        if model_file is not None:
            self._reject_parent_checkpoint()

        # evaluate for each criteria label
        best_result_criteria = {}
        best_epoch_id = 0
        for label in self.label_fields:
            print(f'Evaluate label {label}')

            # set label
            eval_data.dataset.label_field = label

            # evaluate model using eval_data
            test_result, best_epoch_id = self.general_trainer[label].evaluate(eval_data,
                                                                              load_best_model=load_best_model,
                                                                              show_progress=show_progress)
            best_result_criteria[label] = test_result

        return best_result_criteria, best_epoch_id


class OverallRPTrainer(MultiCriteriaTrainer):
    """Train an overall rating network from criterion vectors.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence): Fold datasets in training, validation and test order.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.
    """

    def __init__(self, config, model, built_datasets, fold_id=None, caller=None):
        """Initialize OverallRPTrainer with the arguments documented on the class."""
        super(OverallRPTrainer, self).__init__(config, model, built_datasets, fold_id, caller)

        # update saved model file name
        self.saved_model_file = self.construct_saved_model_file()

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Fit the overall rating network on criterion vectors.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is True.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict or None: Selected overall validation result.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """
        train_data, valid_data = selection_inputs(self, train_data, valid_data)

        # construct multi criteria rating tensor
        train_data.dataset.inter_feat.interaction[self.criteria_vector_name] = self.construct_criteria_tensor(
            train_data)
        valid_data.dataset.inter_feat.interaction[self.criteria_vector_name] = self.construct_criteria_tensor(
            valid_data)

        # train criteria rating for overall rating model
        best_result = super().fit(train_data, valid_data, verbose=verbose, saved=saved, show_progress=show_progress)

        return best_result

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate overall ratings from criterion vectors with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """

        if not eval_data:
            return

        # construct multi criteria rating tensor if needed
        if self.criteria_vector_name not in eval_data.dataset.inter_feat.interaction:
            eval_data.dataset.inter_feat.interaction[self.criteria_vector_name] = \
                self.construct_criteria_tensor(eval_data)

        # evaluate overall rating model
        best_result, best_epoch_id = super().evaluate(eval_data, load_best_model=load_best_model, model_file=model_file,
                                                      show_progress=show_progress)

        return best_result, best_epoch_id


class CombRPTrainer(_CompositeCheckpointGuard, MultiCriteriaTrainer):
    """Fit the criterion stage before the overall rating stage.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence or None): Fold datasets in training, validation and test order.
            Default is None.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.
    """

    def __init__(self, config, model, built_datasets=None, fold_id=None, caller=None):
        """Initialize CombRPTrainer with the arguments documented on the class."""
        super(CombRPTrainer, self).__init__(config, model, built_datasets, fold_id, caller)

        # get trainer for criteria rating model and # reset related configuration settings
        criteria_config = copy.deepcopy(config)
        criteria_config.final_config_dict.pop('overall_model')
        criteria_config.final_config_dict.pop('MODEL_TYPE')
        criteria_config.final_config_dict.update(criteria_config.final_config_dict.pop('criteria_model'))
        self.criteria_config = MCConfig(model=criteria_config.final_config_dict['model'],
                                        config_dict=criteria_config.final_config_dict)
        init_seed(config['seed'], True)

        # Keep the criterion stage focused on prediction by disabling sorting.
        criteria_config['sorting_algorithm'] = None
        criteria_config['sorting_weight'] = 0
        self.model.criteria_model.sorting_algorithm = None
        self.model.criteria_model.sorting_weight = 0

        caller_name = config['model']
        if self.caller:
            caller_name = self.caller + '-' + caller_name

        # get three data samplers: (train_sampler, valid_sampler, test_sampler) for criteria model
        self.criteria_samplers = create_samplers(self.criteria_config, dataset=None, built_datasets=self.built_datasets)

        # get criteria trainer
        self.criteria_trainer = \
            get_trainer(self.criteria_config['MODEL_TYPE'], self.criteria_config['model']) \
                (self.criteria_config, self.model.criteria_model, built_datasets=self.built_datasets,
                 fold_id=self.fold_id, caller=caller_name)

        # get overall rating model trainer and # reset related configuration settings
        overall_config = copy.deepcopy(config)
        # remove criteria model config
        overall_config.final_config_dict.pop('criteria_model')
        overall_config.final_config_dict.pop('MODEL_TYPE')
        overall_config.final_config_dict.update(overall_config.final_config_dict.pop('overall_model'))
        self.overall_config = MCConfig(model=overall_config.final_config_dict['model'],
                                       config_dict=overall_config.final_config_dict)
        init_seed(config['seed'], True)

        # get three data samplers: (train_sampler, valid_sampler, test_sampler) for overall model
        self.overall_samplers = create_samplers(self.overall_config, dataset=None, built_datasets=self.built_datasets)

        self.overall_trainer = \
            get_trainer(self.overall_config['MODEL_TYPE'], self.overall_config['model']) \
                (self.overall_config, self.model.overall_model, built_datasets=self.built_datasets,
                 fold_id=self.fold_id, caller=caller_name)

        # multi criteria rating sorting score weight
        self.sorting_weight = min(1, config['sorting_weight'] if config['sorting_weight'] else 0)

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Train the criterion stage and then fit the overall predictor when required.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is True.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict: Separate criteria_training and overall_training results.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """
        train_data, valid_data = selection_inputs(self, train_data, valid_data)

        if show_progress:
            print('\nStart criteria model training ...')

        # prepare training and validation data for criteria model training
        criteria_train_data = get_dataloader(self.criteria_config, 'train')(self.criteria_config, train_data.dataset,
                                                                            self.criteria_samplers[0], shuffle=True)
        criteria_valid_data = get_dataloader(self.criteria_config, 'valid')(self.criteria_config, valid_data.dataset,
                                                                            self.criteria_samplers[1], shuffle=False)

        # fit criteria model
        criteria_fit_results = self.criteria_trainer.fit(criteria_train_data, criteria_valid_data, verbose=verbose,
                                                         saved=saved, show_progress=show_progress)
        if show_progress:
            print('\nBest criteria evaluation results average:')
            print(criteria_fit_results)

        overall_fit_results = None
        if self.sorting_weight < 1:
            # train overall rating model
            if show_progress:
                print('\nStart overall rating training ...')

            # prepare data for overall model training
            overall_train_data = get_dataloader(self.overall_config, 'train')(self.overall_config,
                                                                              train_data.dataset,
                                                                              self.overall_samplers[0], shuffle=True)
            overall_valid_data = get_dataloader(self.overall_config, 'valid')(self.overall_config,
                                                                              valid_data.dataset,
                                                                              self.overall_samplers[1], shuffle=False)

            overall_fit_results = self.overall_trainer.fit(overall_train_data, overall_valid_data, verbose=verbose,
                                                           saved=saved, show_progress=show_progress)

            if show_progress:
                print('\nBest overall rating evaluation results:')
                print(overall_fit_results)
                print('')
        else:
            self.overall_trainer.best_model_state['epoch'] = 0

        self.best_model_state['epoch'] = {'criteria': self.criteria_trainer.best_model_state['epoch'],
                                          'overall': self.overall_trainer.best_model_state['epoch']}

        return {'criteria_training': criteria_fit_results, 'overall_training': overall_fit_results}

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate the combined predictor with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """
        if model_file is not None:
            self._reject_parent_checkpoint()

        if not eval_data:
            return

        # set for evaluation
        self.model.criteria_model.eval()
        self.model.overall_model.eval()

        # set up evaluation function
        if isinstance(eval_data, FullSortEvalDataLoader):
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                # get item feature name such as: movie_id
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        else:
            eval_func = self._neg_sample_batch_eval

        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.tot_item_num = eval_data.dataset.item_num  # get total item number in evaluation data

        iter_data = (
            tqdm(
                eval_data,
                total=len(eval_data),
                ncols=100,
                desc=set_color("Evaluate   ", 'pink'),
            ) if show_progress else eval_data
        )

        for batch_idx, batched_data in enumerate(iter_data):
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))
            if self.config.get('rating_prediction') and self.config['eval_type'] == EvaluatorType.VALUE:
                auc = self.evaluator.metric_class.get('auc')
                if auc is not None and 'auc' in self.evaluator.metrics:
                    auc.users.append(interaction[self.config['USER_ID_FIELD']].detach().cpu().numpy().reshape(-1))
            self.eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)
        self.eval_collector.model_collect(self.model)
        struct = self.eval_collector.get_data_struct()
        result = self.evaluator.evaluate(struct)

        criteria_best_epoch_id = self.criteria_trainer.best_model_state['epoch'] \
            if self.criteria_trainer.best_model_state else 0
        overall_best_epoch_id = self.overall_trainer.best_model_state['epoch'] \
            if self.overall_trainer.best_model_state else 0

        return result, {'criteria': criteria_best_epoch_id, 'overall': overall_best_epoch_id}


class JointRPTrainer(MultiCriteriaTrainer):
    """Fit shared parameters and evaluate the individual rating columns.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence or None): Fold datasets in training, validation and test order.
            Default is None.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.

    Raises:
        ValueError: The overall rating is absent from the target fields.
    """

    def __init__(self, config, model, built_datasets=None, fold_id=None, caller=None):

        """Initialize JointRPTrainer with the arguments documented on the class."""
        super(JointRPTrainer, self).__init__(config, model, built_datasets, fold_id, caller)
        self.decimal_place = config['metric_decimal_place']
        self.config['LABEL_FIELD'] = self.criteria_vector_name
        self.criteria_results = None
        self.best_criteria_results = None

        # update saved model file name
        self.saved_model_file = self.construct_saved_model_file()

        try:
            # get index if overall rating.
            # This is needed since overall rating may be at any position in the config file
            self.overall_label_idx = self.label_fields.index(config['RATING_FIELD'])
        except ValueError:
            self.overall_label_idx = None

        if self.config['eval_type'] == EvaluatorType.RANKING and self.overall_label_idx is None:
            raise ValueError(f"overall rating label '{config['RATING_FIELD']}' is not in {self.label_fields}")

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Fit the joint output network and track its validation result.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is True.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict or None: Best validation metrics when available.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """
        train_data, valid_data = selection_inputs(self, train_data, valid_data)

        # construct multi criteria rating tensor for evaluation purpose
        if valid_data:
            valid_data.dataset.inter_feat.interaction[self.criteria_vector_name] = \
                self.construct_criteria_tensor(valid_data)

        # run parent fit() method
        super().fit(train_data, valid_data=valid_data, verbose=verbose, saved=saved, show_progress=show_progress,
                    callback_fn=callback_fn)

        if show_progress and self.config['eval_type'] == EvaluatorType.VALUE:
            print('\nBest criteria evaluation results:')
            if self.best_criteria_results:
                self.print_criteria_results(self.best_criteria_results)
            else:
                self.print_criteria_results(self.criteria_results)

        return self.best_valid_result

    def _save_checkpoint(self, epoch, *, state_role, start_epoch=None):
        # Joint is one multi-head leaf; share the safe dual-state writer.
        """Persist current training state and the separately selected best state."""
        super()._save_checkpoint(epoch, state_role=state_role, start_epoch=start_epoch)

    def _full_sort_batch_eval(self, batched_data):
        """Compute catalog scores and mask ineligible entries for one batch."""
        if getattr(self, 'coverage_context', None) is not None:
            return self._cold_full_sort_batch_eval(batched_data)
        interaction, history_index, positive_u, positive_i = batched_data
        # store history info in dict, key = userid, value = a list of rated items
        history = defaultdict(list)
        row_idx, col_idx = history_index
        for user, item in zip(row_idx, col_idx):
            history[user].append(item)
        self.model.setHistory(history)
        with self._set_candidate_history(interaction, history_index):
            try:
                # Note: interaction without item ids
                scores = self.model.full_sort_predict(interaction.to(self.device))
            except NotImplementedError:
                inter_len = len(interaction)
                new_inter = interaction.to(self.device).repeat_interleave(self.tot_item_num)
                batch_size = len(new_inter)
                new_inter.update(self.item_tensor.repeat(inter_len))
                if batch_size <= self.test_batch_size:
                    scores = protocol_predict(self.model, new_inter, ranking=True)
                else:
                    scores = self._spilt_predict(new_inter, batch_size, ranking=True)
        # Legacy vector full-sort implementations still identify the overall
        # column; the explicit ranking API already returns one scalar per row.
        if scores.ndim > 1:
            scores = scores[:, self.overall_label_idx]

        # convert to user-item matrix
        scores = scores.view(-1, self.tot_item_num)
        scores[:, 0] = -np.inf
        if history_index is not None:
            row_idx, col_idx = history_index
            scores[row_idx.long(), col_idx.long()] = -np.inf
        return interaction, scores, positive_u, positive_i

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate the joint output columns with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """
        if not eval_data:
            return

        checkpoint_epoch = None
        if not self.early_stopping_enabled and model_file is None:
            load_best_model = False
        if self.restore_cv_best and load_best_model and model_file is None:
            self._restore_cv_best()
            load_best_model = False

        # construct multi criteria rating tensor if needed
        if self.criteria_vector_name not in eval_data.dataset.inter_feat.interaction:
            eval_data.dataset.inter_feat.interaction[self.criteria_vector_name] = \
                self.construct_criteria_tensor(eval_data)

        if load_best_model:
            if model_file:
                checkpoint_file = model_file
            else:
                checkpoint_file = self.saved_model_file  # use saved the model of the trainer object

            max_retries = 10
            retry_wait_seconds = 3
            checkpoint = None
            for _ in range(max_retries):
                if os.access(checkpoint_file, os.F_OK) and os.access(checkpoint_file, os.R_OK):
                    checkpoint = self._load_checkpoint_file(checkpoint_file)
                    break
                from time import sleep
                sleep(retry_wait_seconds)

            if checkpoint is None:
                raise RuntimeError(f'Failed to load checkpoint after {max_retries} retries: {checkpoint_file}')

            self._load_prediction_state(checkpoint['current'])
            checkpoint_epoch = checkpoint['current']['epoch']
            self._cold_checkpoint_prediction = {'epoch': checkpoint_epoch,
                                                'state_role': checkpoint.get('state_role', 'unknown_legacy')}
            message_output = 'Loading model structure and parameters from {}'.format(checkpoint_file)
            self.logger.info(message_output)

        self.model.eval()

        if isinstance(eval_data, FullSortEvalDataLoader):
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                # get item feature name such as: movie_id
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        else:
            eval_func = self._neg_sample_batch_eval

        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.tot_item_num = eval_data.dataset.item_num  # get total item number in evaluation data

        iter_data = (
            tqdm(
                eval_data,
                total=len(eval_data),
                ncols=100,
                desc=set_color("Evaluate   ", 'pink'),
            ) if show_progress else eval_data
        )

        for batch_idx, batched_data in enumerate(iter_data):
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))

            if self.config.get('rating_prediction') and self.config['eval_type'] == EvaluatorType.VALUE:
                auc = self.evaluator.metric_class.get('auc')
                if auc is not None and 'auc' in self.evaluator.metrics:
                    auc.users.append(interaction[self.config['USER_ID_FIELD']].detach().cpu().numpy().reshape(-1))
            self.eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)

        self.eval_collector.model_collect(self.model)
        struct = self.eval_collector.get_data_struct()

        # calculate criteria rating metric for value metric type
        if self.config['eval_type'] == EvaluatorType.VALUE:
            average_results, criteria_results = self.criteria_evaluate(struct)
            self.criteria_results = criteria_results
        else:
            average_results = self.evaluator.evaluate(struct)
            self.criteria_results = None

        # print results
        if show_progress and self.criteria_results:
            self.print_criteria_results(self.criteria_results)

        best_epoch_id = (checkpoint_epoch if checkpoint_epoch is not None else
                         self.best_model_state['epoch'] if self.best_model_state else 0)

        return average_results, best_epoch_id

    @staticmethod
    def print_criteria_results(criteria_result):
        """Print the metrics collected for each rating field.

        Args:
            criteria_result (dict): Per-field results to display.

        Returns:
            None.
        """
        for key in criteria_result.keys():
            print(key, criteria_result[key])

    def criteria_evaluate(self, struct):
        """Evaluate the rating columns separately under label-specific metric policies.

        Args:
            struct (DataStruct): Collected labels and scores for all output columns.

        Returns:
            tuple: Mean metrics and per-label metric dictionaries.
        """
        # evaluate for each criteria

        results = {}
        for i, label in enumerate(self.label_fields):
            criteria_struct = copy.deepcopy(struct)
            criteria_struct['data.label'] = struct['data.label'][:, i]
            criteria_struct['rec.score'] = struct['rec.score'][:, i]
            with self.evaluator.for_label(label):
                criteria_result = self.evaluator.evaluate(criteria_struct)
            results[label] = criteria_result

        # Preserve the original array width/column order and mean operations for
        # non-AUC metrics. AUC is now solely the overall column, never a mean of
        # unrelated criterion AUCs.
        metric_names = self.evaluator.requested_metrics
        result_array = np.zeros((len(results), len(metric_names)), float)
        for i, label in enumerate(results):
            for j, key in enumerate(metric_names):
                if key in results[label]:
                    result_array[i, j] = results[label][key]

        average_results = {}
        for j, key in enumerate(metric_names):
            if key == 'auc':
                overall = results.get(self.config['RATING_FIELD'], {})
                if 'auc' in overall:
                    average_results['auc'] = overall['auc']
            else:
                average_results[key] = round(result_array[:, j].mean(), self.decimal_place)

        return average_results, results


class HybridRPTrainer(_CompositeCheckpointGuard, MultiCriteriaTrainer):
    """Train the active child models and track epochs by ensemble slot.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence or None): Fold datasets in training, validation and test order.
            Default is None.
        fold_id (int or None): Zero-based fold identifier. Default is None.
    """

    def __init__(self, config, model, built_datasets=None, fold_id=None):
        """Initialize HybridRPTrainer with the arguments documented on the class."""
        super(HybridRPTrainer, self).__init__(config, model, built_datasets, fold_id)

        # get sub model object
        self.sub_model = model.sub_model
        self.sub_model_name = model.sub_model_name
        self.sub_model_config = []
        self.ranking_weight = config['ranking_weight']

        self.train_neg_sample_args = config['train_neg_sample_args']

        # get trainer for each sub model
        self.sub_model_trainer = []
        for stage_idx, (model, sub_model_config) in enumerate(zip(self.sub_model, config.final_config_dict['sub_models'])):
            # set up config for each sub model
            root_config = copy.deepcopy(config)
            root_config.final_config_dict.pop('sub_models')
            root_config.final_config_dict.pop('MODEL_TYPE')
            root_config.final_config_dict.update(sub_model_config)
            # update other related config parameters
            root_config.model = sub_model_config['model']

            root_config = MCConfig(model=root_config['model'], config_dict=root_config.final_config_dict)
            init_seed(config['seed'], True)

            # get trainer for each sub model
            if root_config['MODEL_TYPE'] == MCModelType.MULTICRITERIA:
                sub_trainer = get_trainer(root_config['MODEL_TYPE'], root_config['model']) \
                    (root_config, model, self.built_datasets, self.fold_id, caller=f"{config['model']}/submodel-{stage_idx}")
            else:
                sub_trainer = get_trainer(root_config['MODEL_TYPE'], root_config['model']) \
                    (root_config, model, self.built_datasets)

                # Include the submodel slot even when two slots use the same model.
                sub_trainer.saved_model_file = self.construct_saved_model_file(
                    target=root_config['model'], post_fix=f'submodel-{stage_idx}')

            self.sub_model_trainer.append(sub_trainer)

            # save sub model config
            self.sub_model_config.append(root_config)

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Train child recommenders in configured order.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is True.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            list: Child training results in execution order.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """
        train_data, valid_data = selection_inputs(self, train_data, valid_data)

        if show_progress:
            print('\nStart Hybrid model training ...')

        all_fit_results = []
        for trainer, model_name, config, weight in zip(self.sub_model_trainer, self.sub_model_name,
                                                       self.sub_model_config,
                                                       self.ranking_weight):

            if weight == 0.0:
                continue

            # prepare data load for each sub model
            model_samplers = create_samplers(config, dataset=None, built_datasets=self.built_datasets)
            train_data = get_dataloader(config, 'train')(config, self.built_datasets[0], model_samplers[0],
                                                         shuffle=True)
            valid_data = get_dataloader(config, 'evaluation')(config, self.built_datasets[1], model_samplers[1],
                                                              shuffle=False)

            # train sub model
            fit_results = trainer.fit(train_data, valid_data, verbose=verbose, saved=saved, show_progress=show_progress)
            if show_progress:
                print(f'\nBest sub model {model_name} results average:')
                print(fit_results)

            all_fit_results.append(fit_results)

        return all_fit_results

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate the weighted ensemble with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """
        if model_file is not None:
            self._reject_parent_checkpoint()

        if not eval_data:
            return

        # set for evaluation
        for model in self.sub_model:
            model.eval()

        # set up evaluation function
        if isinstance(eval_data, FullSortEvalDataLoader):
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                # get item feature name such as: movie_id
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        else:
            eval_func = self._neg_sample_batch_eval

        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.tot_item_num = eval_data.dataset.item_num  # get total item number in evaluation data

        iter_data = (
            tqdm(
                eval_data,
                total=len(eval_data),
                ncols=100,
                desc=set_color("Evaluate   ", 'pink'),
            ) if show_progress else eval_data
        )

        for batch_idx, batched_data in enumerate(iter_data):
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))
            if self.config.get('rating_prediction') and self.config['eval_type'] == EvaluatorType.VALUE:
                auc = self.evaluator.metric_class.get('auc')
                if auc is not None and 'auc' in self.evaluator.metrics:
                    auc.users.append(interaction[self.config['USER_ID_FIELD']].detach().cpu().numpy().reshape(-1))
            self.eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)
        self.eval_collector.model_collect(self.model)
        struct = self.eval_collector.get_data_struct()
        result = self.evaluator.evaluate(struct)

        # Epoch identity follows the original configuration slot, including gaps
        # for zero-weight slots. Model names are display metadata, not unique keys.
        best_result_epoch = {}
        for slot, (trainer, model_name, weight) in enumerate(
                zip(self.sub_model_trainer, self.sub_model_name, self.ranking_weight)):
            if weight == 0.0:
                continue
            best_result_epoch[f'slot_{slot}'] = {
                'model_name': model_name, 'epoch': trainer.best_model_state['epoch']}

        return result, best_result_epoch


class CriteriaSortTrainer(_CompositeCheckpointGuard, MultiCriteriaTrainer):
    """Fit the criterion predictor and any overall predictor required for ranking.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        built_datasets (sequence): Fold datasets in training, validation and test order.
        fold_id (int or None): Zero-based fold identifier. Default is None.
        caller (str or None): Name of the calling model or training stage. Default is None.
    """

    def __init__(self, config, model, built_datasets, fold_id=None, caller=None):
        """Initialize CriteriaSortTrainer with the arguments documented on the class."""
        super(CriteriaSortTrainer, self).__init__(config, model, built_datasets, fold_id, caller)

        # set up log file name
        caller_name = config['model']
        if self.caller:
            caller_name = self.caller + '-' + caller_name

        # get criteria model
        self.criteria_model = model.criteria_model

        # get trainer for criteria rating model and # reset related configuration settings
        criteria_config = copy.deepcopy(config)
        criteria_config.final_config_dict.update(criteria_config.final_config_dict.pop('criteria_model'))
        criteria_config.final_config_dict.pop('MODEL_TYPE')
        criteria_config = MCConfig(model=criteria_config.final_config_dict['model'],
                                   config_dict=criteria_config.final_config_dict)
        init_seed(config['seed'], True)

        self.criteria_config = criteria_config

        # get criteria trainer
        self.criteria_trainer = \
            get_trainer(criteria_config['MODEL_TYPE'], criteria_config['model']) \
                (self.criteria_config, self.criteria_model, self.built_datasets, self.fold_id, caller=caller_name)

        # get general model training if needed
        self.overall_model = model.overall_model
        if (config['sub_sort'] == 'OverallRatingRanking'
                or config['sorting_algorithm'] == 'OverallRatingRanking') and self.overall_model is not None:
            overall_config = copy.deepcopy(config)
            overall_config.final_config_dict.update(overall_config.final_config_dict.pop('overall_model'))
            overall_config.final_config_dict.pop('MODEL_TYPE')
            overall_config.final_config_dict.pop('criteria_model')
            overall_config = MCConfig(model=overall_config.final_config_dict['model'],
                                      config_dict=overall_config.final_config_dict)
            init_seed(config['seed'], True)

            self.overall_config = overall_config

            # get overall rating trainer
            self.overall_trainer = \
                get_trainer(overall_config['MODEL_TYPE'], overall_config['model']) \
                    (self.overall_config, self.overall_model, built_datasets=self.built_datasets,
                     fold_id=self.fold_id, caller=caller_name)
        else:
            self.overall_trainer = None

    def fit(self, train_data, valid_data=None, verbose=True, saved=True, show_progress=False, callback_fn=None):
        """Fit the stages used by the configured sorter.

        Args:
            train_data (DataLoader): Training batches for the current fold.
            valid_data (DataLoader or None): Validation batches for selection, when available.
                Default is None.
            verbose (bool): Log training details for each epoch. Default is True.
            saved (bool): Allow checkpoint writes during fitting. Default is True.
            show_progress (bool): Display batch progress during processing. Default is False.
            callback_fn (Callable or None): Optional callback receiving the epoch and validation
                score. Default is None.

        Returns:
            dict: Criterion and optional overall stage results.

        Raises:
            ValueError: Selection lacks usable validation data or a training input is invalid.
        """
        train_data, valid_data = selection_inputs(self, train_data, valid_data)

        if show_progress:
            print('\nStart criteria model training ...')

        # prepare data load for each sub model
        train_sampler, valid_sampler, _ = create_samplers(self.criteria_config, dataset=None,
                                                          built_datasets=self.built_datasets)
        criteria_train_data = get_dataloader(self.criteria_config, 'train') \
            (self.criteria_config, self.built_datasets[0], train_sampler, shuffle=True)
        criteria_valid_data = get_dataloader(self.criteria_config, 'evaluation') \
            (self.criteria_config, self.built_datasets[1], valid_sampler, shuffle=False)

        # run criteria model training
        criteria_fit_results = self.criteria_trainer.fit(criteria_train_data, criteria_valid_data, verbose=verbose,
                                                         saved=saved, show_progress=show_progress)
        if show_progress:
            print('\nBest criteria evaluation results average:')
            print(criteria_fit_results)

        self.best_model_state['epoch'] = {'criteria': self.criteria_trainer.best_model_state['epoch']}

        # fit general model if needed
        if self.overall_trainer is not None:
            # prepare data load for each sub model
            train_sampler, valid_sampler, _ = create_samplers(self.overall_config, dataset=None,
                                                              built_datasets=self.built_datasets)
            overall_train_data = get_dataloader(self.overall_config, 'train') \
                (self.overall_config, self.built_datasets[0], train_sampler, shuffle=True)
            overall_valid_data = get_dataloader(self.overall_config, 'evaluation') \
                (self.overall_config, self.built_datasets[1], valid_sampler, shuffle=False)

            if show_progress:
                print('\nStart overall rating model training ...')

            # Fit the optional overall predictor after the criterion stage.
            overall_fit_results = self.overall_trainer.fit(overall_train_data, overall_valid_data, verbose=verbose,
                                                           saved=saved, show_progress=show_progress)
            if show_progress:
                print('\nBest overall rating evaluation results average:')
                print(overall_fit_results)

            self.best_model_state['epoch']['overall'] = self.overall_trainer.best_model_state['epoch']

        results = {'criteria_training': criteria_fit_results}
        if self.overall_trainer is not None:
            results['overall_training'] = overall_fit_results
        return results

    @torch.no_grad()
    @protocol_evaluation
    def evaluate(self, eval_data, load_best_model=True, model_file=None, show_progress=False):
        """Evaluate the sorted candidates with the requested model state.

        Args:
            eval_data (DataLoader): Batches on which to compute the configured metrics.
            load_best_model (bool): Request restoration of the selected weights before evaluation.
                Default is True.
            model_file (str or Path or None): Checkpoint to use instead of the trainer's default
                file. Default is None.
            show_progress (bool): Display batch progress during processing. Default is False.

        Returns:
            tuple: Metrics and selected epoch information for the model or its components.

        Raises:
            RuntimeError: Required model state cannot be restored.
            ValueError: Prediction data or candidate scores are invalid.
        """
        if model_file is not None:
            self._reject_parent_checkpoint()

        if not eval_data:
            return

        # construct multi criteria rating tensor if needed
        if self.overall_model and self.overall_model._get_name() == 'OverallRP' \
                and self.criteria_vector_name not in eval_data.dataset.inter_feat.interaction:
            eval_data.dataset.inter_feat.interaction[self.criteria_vector_name] = \
                self.construct_criteria_tensor(eval_data)

        # set for evaluation
        self.criteria_model.eval()

        # set up evaluation function
        if isinstance(eval_data, FullSortEvalDataLoader):
            eval_func = self._full_sort_batch_eval
            if self.item_tensor is None:
                # get item feature name such as: movie_id
                self.item_tensor = eval_data.dataset.get_item_feature().to(self.device)
        else:
            eval_func = self._neg_sample_batch_eval

        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.tot_item_num = eval_data.dataset.item_num  # get total item number in evaluation data

        iter_data = (
            tqdm(
                eval_data,
                total=len(eval_data),
                ncols=100,
                desc=set_color("Evaluate   ", 'pink'),
            ) if show_progress else eval_data
        )

        evaluation_start = time()
        for batch_idx, batched_data in enumerate(iter_data):
            start_time = time()
            interaction, scores, positive_u, positive_i = eval_func(batched_data)
            if self.gpu_available and show_progress:
                iter_data.set_postfix_str(set_color('GPU RAM: ' + get_gpu_usage(self.device), 'yellow'))
            if self.config.get('rating_prediction') and self.config['eval_type'] == EvaluatorType.VALUE:
                auc = self.evaluator.metric_class.get('auc')
                if auc is not None and 'auc' in self.evaluator.metrics:
                    auc.users.append(interaction[self.config['USER_ID_FIELD']].detach().cpu().numpy().reshape(-1))
            self.eval_collector.eval_batch_collect(scores, interaction, positive_u, positive_i)
            self.logger.debug('CriteriaSort batch %s: %.3fs; elapsed %.3fs',
                              batch_idx, time() - start_time, time() - evaluation_start)
        self.eval_collector.model_collect(self.model)
        struct = self.eval_collector.get_data_struct()
        result = self.evaluator.evaluate(struct)

        criteria_best_epoch_id = self.criteria_trainer.best_model_state['epoch'] \
            if self.criteria_trainer.best_model_state else 0

        epochs = {'criteria': criteria_best_epoch_id}
        if self.overall_trainer is not None:
            epochs['overall'] = self.overall_trainer.best_model_state['epoch']
        return result, epochs
