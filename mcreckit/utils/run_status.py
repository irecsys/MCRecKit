"""Record the resolved run identity, progress and validated result publication."""

import csv
import hashlib
import io
import json
import math
import os
import tempfile
from pathlib import Path

STATUS_DIR = Path('log/run_status')
FORMAT_VERSION = 1


def atomic_write(path, content):
    """Write a temporary file and replace the destination atomically.

    Args:
        path (str or Path): File or directory path for this operation.
        content (str): Text to write or validate.

    Returns:
        None.

    Raises:
        OSError: Writing or replacing the destination fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _plain(value):
    """Convert nested settings to deterministic JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _plain(val) for key, val in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted((_plain(val) for val in value), key=str)
    if isinstance(value, (list, tuple)):
        return [_plain(val) for val in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, type):
        return value.__module__ + '.' + value.__qualname__
    return str(value)


def configuration_identity(files, serial=False, config=None):
    """Identify the input documents and resolved values of a run.

    Args:
        files (sequence): Input files in resolution order.
        serial (bool): Whether execution forces sequential folds. Default is False.
        config (MCConfig or None): Resolved configuration. Supply this even though the signature
            permits None. Default is None.

    Returns:
        dict: Configuration identity including the resolved settings digest.
    """
    from mcreckit.config.v2 import native_configuration_identity
    resolved = config.final_config_dict.copy()
    for k in ('time_id','config_file_list'):
        resolved.pop(k, None)
    return native_configuration_identity(config, files, serial, resolved)


def valid_csv(content):
    """Check result columns and numeric values while allowing undefined AUC.

    Args:
        content (str): Text to write or validate.

    Returns:
        bool: True for accepted CSV content.
    """
    try:
        rows = list(csv.reader(io.StringIO(content)))
        if len(rows) < 2 or not rows[0] or not all(rows[0]) or len(set(rows[0])) != len(rows[0]):
            return False
        for idx, row in enumerate(rows[1:]):
            if len(row) != len(rows[0]):
                return False
            for key, item in zip(rows[0], row):
                if key == 'fold' and item != str(idx):
                    return False
                if key.lower() == 'auc' and item.lower() == 'nan':
                    continue
                if not math.isfinite(float(item)):
                    return False
        return True
    except (ValueError, csv.Error, TypeError):
        return False


class RunStatus:
    """Track progress and publish completed results for one run.

    Args:
        run_id (str): Nonempty lowercase hexadecimal run identifier.
        identity (dict): Configuration identity to store with the run.

    Raises:
        ValueError: The run ID is not hexadecimal.
    """
    def __init__(self, run_id, identity):
        """Initialize RunStatus with the arguments documented on the class."""
        if not run_id or any(c not in '0123456789abcdef' for c in run_id):
            raise ValueError('run id must be hexadecimal')
        self.path = STATUS_DIR / (run_id + '.json')
        self.record = {'format_version': FORMAT_VERSION, 'run_id': run_id,
                       'identity': identity, 'status': 'running',
                       'folds': {'completed': 0, 'expected': None}}
        self.save()

    def save(self):
        """Persist the current status atomically.

        Returns:
            None.

        Raises:
            OSError: The status file cannot be written.
        """
        atomic_write(self.path, json.dumps(self.record, indent=2, sort_keys=True) + '\n')

    def progress(self, completed, expected):
        """Record the number of completed and expected folds.

        Args:
            completed (int): Number of folds completed so far.
            expected (int): Total number of folds in the run.

        Returns:
            None.
        """
        self.record['folds'] = {'completed': completed, 'expected': expected}
        self.save()

    def fail(self, error):
        """Record the failure and its diagnostic message.

        Args:
            error (BaseException): Failure to record in the status document.

        Returns:
            None.
        """
        self.record.update(status='failed', error={'type': type(error).__name__, 'message': str(error)})
        self.save()


    def succeed(self, csv_path, content):
        """Validate the completed fold count and publish the CSV and success state.

        Args:
            csv_path (str or Path): Destination for the final result table.
            content (str): Text to write or validate.

        Returns:
            None.

        Raises:
            ValueError: Results are invalid or lack one row per completed fold.
            OSError: Publication fails.
        """
        if not valid_csv(content):
            raise ValueError('refusing to publish an invalid result CSV')
        folds = self.record['folds']
        if not folds['expected'] or folds['completed'] != folds['expected']:
            raise ValueError('refusing to publish incomplete folds')
        if len(list(csv.reader(io.StringIO(content)))) != folds['expected'] + 1:
            raise ValueError('CSV must contain exactly one row per completed fold')
        csv_path = Path(csv_path)
        try:
            atomic_write(csv_path, content)
            self.record.update(status='succeeded', result_csv=str(csv_path),
                               result_sha256=hashlib.sha256(content.encode()).hexdigest())
            self.save()
        except BaseException:
            # Only this attempt's unique artifact is rolled back; historical files stay intact.
            csv_path.unlink(missing_ok=True)
            self.record['status'] = 'running'
            raise
