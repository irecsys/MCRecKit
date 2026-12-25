"""Format run logs and isolate output from individual folds."""

# @Time : 2024/10/24
# @Author : Yong Zheng


import logging
from contextlib import contextmanager
from urllib.parse import quote
import os

from colorama import init
from colorlog import colorlog
from recbole.utils import ensure_dir, get_local_time
from recbole.utils.logger import log_colors_config, RemoveColorFilter


def warn_criteria_parallel_disabled(logger):
    """Log the serial criterion fitting policy.

    Args:
        logger (logging.Logger): Destination for run messages.

    Returns:
        None.
    """
    if not getattr(logger, '_mcreckit_criteria_parallel_disabled_warned', False):
        logger.warning('Per-criterion threads are disabled. See MIGRATION.md.')
        logger._mcreckit_criteria_parallel_disabled_warned = True


def init_logger(config):
    """Configure the run log and console output.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        tuple: File handler and run log path.

    Raises:
        OSError: The log destination cannot be created.
    """
    logging.getLogger()._mcreckit_criteria_parallel_disabled_warned = False
    init(autoreset=True)
    LOGROOT = './log/'
    dir_name = os.path.dirname(LOGROOT)
    ensure_dir(dir_name)

    if config.config_file_name:
        cfg_name = config.config_file_name.replace('\\', '/')
        log_file_name = os.path.splitext(cfg_name.split('/')[-1])[0]


        if config['sorting_weight'] is not None and float(config['sorting_weight']) > 0:
            log_file_name = log_file_name + "_" + config['sorting_algorithm'] + "-w=" + str(config['sorting_weight'])
        if config['MULTI_LABEL_FIELD'] and config['LABEL_FIELD'] in config['MULTI_LABEL_FIELD']:
            log_file_name = log_file_name + "_OverallRating"
        prefix = '{}-{}'.format(config['dataset'], log_file_name)
        logfilename = '{}-({})-{}.log'.format(prefix, config['time_id'], get_local_time())
    else:
        logfilename = '{}-{}-({})-{}.log'.format(config['dataset'], config['model'], config['time_id'],
                                                 get_local_time())

    logfilepath = os.path.join(LOGROOT, logfilename)

    filefmt = "%(asctime)-15s %(levelname)s  %(message)s"
    filedatefmt = "%a %d %b %Y %H:%M:%S"
    fileformatter = logging.Formatter(filefmt, filedatefmt)

    sfmt = "%(log_color)s%(asctime)-15s %(levelname)s  %(message)s"
    sdatefmt = "%d %b %H:%M"
    sformatter = colorlog.ColoredFormatter(sfmt, sdatefmt, log_colors=log_colors_config)
    if config['state'] is None or config['state'].lower() == 'info':
        level = logging.INFO
    elif config['state'].lower() == 'debug':
        level = logging.DEBUG
    elif config['state'].lower() == 'error':
        level = logging.ERROR
    elif config['state'].lower() == 'warning':
        level = logging.WARNING
    elif config['state'].lower() == 'critical':
        level = logging.CRITICAL
    else:
        level = logging.INFO

    fh = logging.FileHandler(logfilepath)
    fh.setLevel(level)
    fh.setFormatter(fileformatter)
    remove_color_filter = RemoveColorFilter()
    fh.addFilter(remove_color_filter)

    sh = logging.StreamHandler()
    sh.setLevel(level)
    sh.setFormatter(sformatter)

    logging.basicConfig(level=level, handlers=[sh, fh])

    return fh, logfilepath


class FoldFormatter(logging.Formatter):
    """Prefix every physical line of a log message with the fold identifier.

    Args:
        fold_id (int): Zero-based fold identifier.
    """
    def __init__(self, fold_id):
        """Initialize FoldFormatter with the arguments documented on the class."""
        super().__init__('%(asctime)s %(levelname)s %(message)s')
        self.prefix = f'[fold={fold_id}] '

    def format(self, record):
        """Apply the fold prefix to the formatted record including continuation lines.

        Args:
            record (logging.LogRecord): Message and formatting arguments.

        Returns:
            str: Complete prefixed message.
        """
        return '\n'.join(self.prefix + line for line in super().format(record).splitlines())


def fold_log_directory(logger, run_id):
    """Resolve the run-specific fold directory beneath the log destination.

    Args:
        logger (logging.Logger): Destination for run messages.
        run_id (str): Stable identifier of this execution.

    Returns:
        str: Absolute directory path.
    """
    directory = next((os.path.dirname(handler.baseFilename) for handler in logger.handlers
                      if isinstance(handler, logging.FileHandler)), './log')
    return os.path.abspath(os.path.join(directory, 'folds', quote(str(run_id), safe='')))


@contextmanager
def fold_logging(config, fold_id, directory):
    """Temporarily direct a fold's messages to its own log.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        fold_id (int): Zero-based fold identifier.
        directory (str or Path): Parent directory for generated files.

    Returns:
        ContextManager: Context yielding the log path and restoring handlers on exit.

    Raises:
        OSError: The fold log cannot be opened.
    """
    root = logging.getLogger()
    old_handlers, old_level = root.handlers[:], root.level
    os.makedirs(directory, exist_ok=True)
    run_id = quote(str(config.get('time_id') or config.get('_checkpoint_run_id')), safe='')
    path = os.path.join(directory, f'run-{run_id}__fold-{fold_id}.log')
    level = {'info': logging.INFO, 'debug': logging.DEBUG, 'warning': logging.WARNING,
             'error': logging.ERROR, 'critical': logging.CRITICAL}.get(
                 (config.get('state') or 'info').lower(), logging.INFO)
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setLevel(level)
    handler.setFormatter(FoldFormatter(fold_id))
    handler.addFilter(RemoveColorFilter())
    root.handlers = [handler]
    root.setLevel(level)
    try:
        yield path
    except Exception:
        root.exception('Fold training/evaluation failed')
        raise
    finally:
        try:
            handler.close()  # FileHandler.close flushes and closes the stream.
        finally:
            root.handlers = old_handlers
            root.setLevel(old_level)
