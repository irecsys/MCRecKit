"""Encode and check versioned model snapshots before restoring state."""

from collections import OrderedDict
from enum import Enum
import pickle

import numpy as np
import torch

CHECKPOINT_FORMAT = 'MCRecKit.single_leaf'
FORMAT_VERSION = 1
_TAG = '__mcreckit_checkpoint_type__'
_DTYPES = {np.dtype(t).str: np.dtype(t) for t in
           (np.int32, np.int64, np.float32, np.float64, np.bool_)}


class CheckpointFormatError(ValueError):
    """Report an incompatible or damaged checkpoint payload."""


def encode_value(value):
    """Encode NumPy data and nested values for restricted tensor loading.

    Args:
        value (object): Value or nested state to inspect or convert.

    Returns:
        object: Encoded payload with tagged NumPy values.

    Raises:
        TypeError: A key, type, dtype or reserved tag cannot be represented.
    """
    if type(value) in (type(None), bool, int, float, str) or type(value) is torch.Tensor:
        return value
    if isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.str not in _DTYPES:
            raise TypeError(f'Unsupported checkpoint NumPy dtype: {value.dtype}')
        if isinstance(value, np.ndarray):
            return {_TAG: 'ndarray', 'dtype': value.dtype.str, 'shape': list(value.shape),
                    'data': torch.from_numpy(value.copy())}
        return {_TAG: 'numpy_scalar', 'dtype': value.dtype.str, 'data': value.item()}
    if type(value) in (dict, OrderedDict):
        if _TAG in value:
            raise TypeError('Reserved checkpoint codec tag in input dictionary')
        result = type(value)()
        for key, item in value.items():
            if type(key) not in (str, int):
                raise TypeError('Checkpoint dictionary keys must be strings or integers')
            result[key] = encode_value(item)
        if isinstance(value, OrderedDict) and hasattr(value, '_metadata'):
            result._metadata = encode_value(value._metadata)
        return result
    if type(value) in (list, tuple):
        return type(value)(encode_value(v) for v in value)
    raise TypeError(f'Unsupported checkpoint value type: {type(value).__module__}.{type(value).__name__}')


def decode_value(value):
    """Reconstruct supported values from a restricted checkpoint payload.

    Args:
        value (object): Value or nested state to inspect or convert.

    Returns:
        object: Decoded scalars, arrays, tensors or containers.

    Raises:
        CheckpointFormatError: A type, tag, shape or dtype is invalid.
    """
    if type(value) in (dict, OrderedDict) and _TAG in value:
        kind, dtype = value[_TAG], _DTYPES.get(value.get('dtype'))
        if dtype is None:
            raise CheckpointFormatError('Unknown checkpoint NumPy dtype')
        if kind == 'ndarray' and set(value) == {_TAG, 'dtype', 'shape', 'data'}:
            data, shape = value['data'], value['shape']
            if type(data) is not torch.Tensor or type(shape) is not list or \
                    any(type(n) is not int or n < 0 for n in shape) or list(data.shape) != shape:
                raise CheckpointFormatError('Invalid checkpoint ndarray shape/tensor')
            array = data.detach().cpu().numpy()
            if array.dtype != dtype:
                raise CheckpointFormatError('Checkpoint ndarray dtype mismatch')
            return array.copy()
        if kind == 'numpy_scalar' and set(value) == {_TAG, 'dtype', 'data'}:
            if type(value['data']) not in (bool, int, float):
                raise CheckpointFormatError('Invalid checkpoint NumPy scalar')
            return np.asarray(value['data'], dtype=dtype)[()]
        raise CheckpointFormatError('Invalid checkpoint codec tag')
    if type(value) in (dict, OrderedDict):
        result = type(value)((k, decode_value(v)) for k, v in value.items())
        if isinstance(value, OrderedDict) and hasattr(value, '_metadata'):
            result._metadata = decode_value(value._metadata)
        return result
    if type(value) in (list, tuple):
        return type(value)(decode_value(v) for v in value)
    if type(value) in (type(None), bool, int, float, str) or type(value) is torch.Tensor:
        return value
    raise CheckpointFormatError(f'Unsupported safe payload type: {type(value).__name__}')


def primitive_config(value):
    """Convert diagnostic settings to portable primitive values.

    Args:
        value (object): Value or nested state to inspect or convert.

    Returns:
        object: Snapshot with enum, device and scalar values converted.

    Raises:
        TypeError: An unsupported object or dictionary key occurs.
    """
    if isinstance(value, Enum):
        return {'enum': type(value).__module__ + '.' + type(value).__name__,
                'name': value.name, 'value': primitive_config(value.value)}
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, np.generic) and value.dtype.str in _DTYPES:
        return value.item()
    if type(value) in (type(None), bool, int, float, str):
        return value
    if type(value) is dict:
        if not all(type(k) is str for k in value):
            raise TypeError('Config snapshot keys must be strings')
        return {k: primitive_config(v) for k, v in value.items()}
    if type(value) in (list, tuple):
        return type(value)(primitive_config(v) for v in value)
    raise TypeError(f'Unsupported diagnostic config value: {type(value).__name__}')


def _number(value):
    """Check for numeric scalars while excluding boolean values."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def same_prediction_state(left, right):
    """Compare nested states exactly, including tensor and array dtypes.

    Args:
        left (object): Prediction state to compare exactly.
        right (object): Prediction state to compare exactly.

    Returns:
        bool: True for matching types, keys, shapes and values.
    """
    if torch.is_tensor(left):
        return torch.is_tensor(right) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and left.dtype == right.dtype and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(
            same_prediction_state(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(
            same_prediction_state(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and bool(left == right)


def validate_checkpoint(cp):
    """Check the version, identity, counters and current and best state relationships.

    Args:
        cp (dict): Versioned checkpoint with current state and optional historical best.

    Returns:
        dict: Original checkpoint after validation.

    Raises:
        CheckpointFormatError: Required state is missing or inconsistent.
    """
    if type(cp) is not dict or cp.get('format') != CHECKPOINT_FORMAT:
        raise CheckpointFormatError('Incompatible checkpoint. See MIGRATION.md.')
    if type(cp.get('format_version')) is not int or cp['format_version'] != FORMAT_VERSION:
        raise CheckpointFormatError('Unsupported checkpoint format_version. See MIGRATION.md.')
    required = {'state_role', 'identity', 'config_snapshot', 'current', 'best',
                'best_selection_required', 'current_is_best'}
    if not required.issubset(cp) or cp['state_role'] not in ('current', 'validation_best'):
        raise CheckpointFormatError('Missing/invalid checkpoint role or fields')
    if type(cp['best_selection_required']) is not bool or type(cp['current_is_best']) is not bool:
        raise CheckpointFormatError('Checkpoint selection flags must be bool')
    identity = cp['identity']
    if type(identity) is not dict or not {'model_class', 'model_name', 'criterion', 'stage', 'run_id', 'fold_id'}.issubset(identity):
        raise CheckpointFormatError('Missing checkpoint identity')
    if not all(type(identity[k]) is str for k in ('model_class', 'model_name', 'run_id')) or \
            any(identity[k] is not None and type(identity[k]) is not str for k in ('criterion', 'stage')) or \
            (identity['fold_id'] is not None and type(identity['fold_id']) is not int):
        raise CheckpointFormatError('Invalid checkpoint identity types')
    if type(cp['config_snapshot']) is not dict or primitive_config(cp['config_snapshot']) != cp['config_snapshot']:
        raise CheckpointFormatError('Invalid primitive config snapshot')
    current, best = cp['current'], cp['best']
    fields = {'state_dict', 'other_parameter', 'optimizer', 'epoch', 'start_epoch', 'cur_step', 'best_valid_score'}
    if type(current) is not dict or not fields.issubset(current):
        raise CheckpointFormatError('Missing current/resume state')
    if not all(type(current[k]) is int for k in ('epoch', 'start_epoch', 'cur_step')) or \
            not _number(current['best_valid_score']) or type(current['optimizer']) is not dict:
        raise CheckpointFormatError('Invalid current counters/optimizer')
    if type(current['state_dict']) not in (dict, OrderedDict):
        raise CheckpointFormatError('Invalid current model state')
    if best is not None:
        fields = {'state_dict', 'other_parameter', 'epoch', 'best_valid_score', 'best_valid_result'}
        if type(best) is not dict or not fields.issubset(best) or type(best['epoch']) is not int or \
                not _number(best['best_valid_score']) or type(best['state_dict']) not in (dict, OrderedDict) or \
                (best['best_valid_result'] is not None and type(best['best_valid_result']) not in (dict, OrderedDict)):
            raise CheckpointFormatError('Invalid historical best snapshot')
        if best['best_valid_score'] != current['best_valid_score']:
            raise CheckpointFormatError('Current counter and best snapshot score disagree')
    if (cp['best_selection_required'] or cp['state_role'] == 'validation_best') and best is None:
        raise CheckpointFormatError('Best-selection checkpoint requires a historical best snapshot')
    if cp['current_is_best'] != (cp['state_role'] == 'validation_best'):
        raise CheckpointFormatError('Current/best role flags disagree')
    if cp['current_is_best'] and (current['epoch'] != best['epoch'] or any(
            not same_prediction_state(current[k], best[k]) for k in ('state_dict', 'other_parameter'))):
        raise CheckpointFormatError('Explicit current==best promise does not match saved states')
    return cp


def save_safe_checkpoint(cp, path):
    """Validate and encode a snapshot for restricted loading.

    Args:
        cp (dict): Versioned checkpoint with current state and optional historical best.
        path (str or Path): File or directory path for this operation.

    Returns:
        None.

    Raises:
        CheckpointFormatError: Snapshot structure is invalid.
        TypeError: A value cannot be encoded.
        OSError: The destination is inaccessible.
    """
    validate_checkpoint(cp)
    torch.save(encode_value(cp), path, _use_new_zipfile_serialization=True)


def load_safe_checkpoint(path, map_location='cpu'):
    """Read a restricted checkpoint, decode values and validate the snapshot.

    Args:
        path (str or Path): File or directory path for this operation.
        map_location (str or torch.device): Device mapping for deserialized tensors. Default is
            'cpu'.

    Returns:
        dict: Validated checkpoint on the requested device.

    Raises:
        CheckpointFormatError: The file is corrupt or incompatible.
    """
    try:
        raw = torch.load(path, map_location=map_location, weights_only=True)
        if (type(raw) is not dict or raw.get('format') != CHECKPOINT_FORMAT
                or raw.get('format_version') != FORMAT_VERSION):
            raise CheckpointFormatError('Unsupported file format')
        return validate_checkpoint(decode_value(raw))
    except (pickle.UnpicklingError, RuntimeError, EOFError, CheckpointFormatError) as exc:
        raise CheckpointFormatError('Incompatible or damaged checkpoint. See MIGRATION.md.') from exc


def load_trusted_legacy_checkpoint(path, map_location='cpu'):
    """Reject unsupported checkpoint formats even when the file is trusted.

    Args:
        path (str or Path): File or directory path for this operation.
        map_location (str or torch.device): Device mapping for deserialized tensors. Default is
            'cpu'.

    Returns:
        None: This call always raises.

    Raises:
        CheckpointFormatError: Legacy loading is disabled.
    """
    raise CheckpointFormatError('Old checkpoints are unsupported. See MIGRATION.md.')
