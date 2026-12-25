"""Run one V2 configuration from the command line."""

import argparse
import copy
import csv
import io
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import uuid

import torch
from recbole.utils import init_seed

from mcreckit.config import MCConfig
from mcreckit.data.utils import create_dataset
from mcreckit.utils.run_status import RunStatus, configuration_identity
from mcreckit.utils.workflow_tools import run_model_training, update_best_log


def main():
    """Run one V2 file, publish the validated fold CSV and print its path.

    With no run path the command selects config/run/itm_MCTF.yaml. Supply --serial to disable
    parallel folds.

    Returns:
        None.

    Raises:
        SystemExit: The command line is invalid.
        ValueError: The configuration or result CSV is invalid.
        EvaluationFailure: Required fold metrics are unavailable.
    """
    multiprocessing.set_start_method('spawn', force=True)
    torch.multiprocessing.set_sharing_strategy('file_system')
    os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '4'
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', default=str(Path(__file__).parent / 'config/run/itm_MCTF.yaml'))
    parser.add_argument('--serial', action='store_true', help='Evaluate folds sequentially.')
    args, unused = parser.parse_known_args()
    if unused or Path(args.run).suffix.lower() not in ('.yaml', '.yml') or not Path(args.run).is_file():
        parser.error('Expected one run file and optional --serial. See MIGRATION.md.')
    sys.argv = sys.argv[:1]
    for folder in ('log', 'log/results', 'saved', 'log_tensorboard'):
        Path(folder).mkdir(parents=True, exist_ok=True)
    status = RunStatus(uuid.uuid4().hex, {'inputs': [Path(args.run).name]})
    try:
        config = MCConfig(config_file_list=[args.run])
        if config['device'].type == 'cpu':
            print('Running on CPU. GPU acceleration is disabled or unavailable.')
        init_seed(config['seed'], True)
        if args.serial:
            config['eval_args']['split']['parallel'] = False
        elif config['eval_args']['split'].get('parallel'):
            config['use_tensorboard'] = False
        status.record['identity'] = configuration_identity([args.run], args.serial, config)
        status.record['config_provenance'] = config.config_provenance
        status.save()
        config['time_id'] = status.record['run_id']
        stem = Path('log/results') / (Path(args.run).stem + '_' + config['time_id'])
        shutil.copyfile(args.run, str(stem) + '_config.yaml')
        dataset = create_dataset(copy.deepcopy(config))
        publication, rows = [], []
        run_model_training(dataset, config, show_progress=config['show_progress'], saved=config['save_pth'],
                           load_best_model=False, run_serial=args.serial, progress=status.progress,
                           publish_best=False, publication=publication, fold_results=rows)
        content = io.StringIO()
        writer = csv.DictWriter(content, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        status.succeed(str(stem) + '_results.csv', content.getvalue())
    except BaseException as error:
        status.fail(error)
        raise
    print('Results saved in', status.record['result_csv'])
    for log_file, best_value in publication:
        try:
            update_best_log(config, log_file, best_value)
        except Exception as error:
            print(f'Warning: could not update best log ({error}).', file=sys.stderr)


if __name__ == '__main__':
    main()
