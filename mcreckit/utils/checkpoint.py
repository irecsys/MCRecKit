"""Construct distinct checkpoint paths for concurrent folds and model instances."""

import hashlib
import os
from urllib.parse import quote
from uuid import uuid4


def ensure_checkpoint_dir(path):
    """Create the checkpoint directory and missing parents if needed.

    Args:
        path (str or Path): File or directory path for this operation.

    Returns:
        None.

    Raises:
        OSError: The path conflicts with a file or cannot be created.
    """
    os.makedirs(path, exist_ok=True)


def checkpoint_run_id(config):
    """Reuse an existing run identifier or allocate one for direct API use.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        str: Identifier shared by checkpoints in the run.
    """
    identity = config.get('time_id') or config.get('_checkpoint_run_id')
    if not identity:
        identity = uuid4().hex  # OS entropy, independent of Python/NumPy/torch RNGs.
        config['_checkpoint_run_id'] = identity
    return str(identity)


def _component(value, limit):
    """Encode a filename component within its length budget."""
    raw = str(value)
    encoded = quote(raw, safe='').replace('_', '%5F')
    if len(encoded) > limit:
        encoded = encoded[:limit - 13] + '-' + hashlib.sha256(raw.encode()).hexdigest()[:12]
    return encoded


def checkpoint_path(config, directory, run_id, fold_id, caller, instance_id, target=None, post_fix=None):
    """Assemble a checkpoint name from run, fold, caller and instance identifiers.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        directory (str or Path): Parent directory for generated files.
        run_id (str): Stable identifier of this execution.
        fold_id (int): Zero-based fold identifier.
        caller (str): Name of the calling model or training stage.
        instance_id (str): Identifier distinguishing trainer instances in one stage.
        target (str or None): Optional criterion name for the checkpoint. Default is None.
        post_fix (str or None): Additional checkpoint filename suffix. Default is None.

    Returns:
        str: Path with a .pth extension beneath the supplied directory.
    """
    stage = '/'.join(str(x) for x in (caller or 'root', config['model'], target) if x is not None)
    name = (f'run-{_component(run_id, 40)}__fold-{_component(fold_id if fold_id is not None else "none", 12)}'
            f'__stage-{_component(stage, 64)}__label-{_component(config.get("LABEL_FIELD"), 24)}')
    if post_fix is not None:
        name += f'__criterion-{_component(post_fix, 24)}'
    # Distinguish repeated instances of the same stage as well as distinct folds/labels.
    return os.path.join(directory, f'{name}__{instance_id}.pth')
