"""Adapt resolved V2 documents to the RecBole configuration interface."""

# @Time : 2024/10/24
# @Author : Qin Ruan, Yong Zheng

import ast
import copy
import os

from recbole.config import Config
from recbole.utils import set_color
from .cv import validate_cv_protocol
from mcreckit.utils import (get_model, general_arguments, training_arguments,
                            evaluation_arguments, dataset_arguments, mcranking_arguments)


class MCConfig(Config):
    """Resolve one run file and initialize native model, data and device settings.

    Set system.use_gpu in the run or its overrides before constructing the configuration. Later
    changes to the parent do not propagate to child configurations.

    Args:
        model (str or type or None): Model selector for direct construction. Leave unset with a
            run file. Default is None.
        dataset (str or None): Dataset selector for direct construction. Leave unset with a run
            file. Default is None.
        config_file_list (list or None): A single V2 run YAML path in a list. Default is None.
        config_dict (dict or None): Programmatic settings. Use the overrides mapping with a V2
            run file. Default is None.

    Raises:
        ValueError: A file list, override or training policy is incompatible with V2.
    """

    def _load_config_files(self, file_list):
        """Resolve a single run file and retain its V2 provenance."""
        if not file_list:
            return {}
        if len(file_list) != 1:
            raise ValueError("Expected a single run file. See MIGRATION.md.")
        from .v2 import resolve
        self._v2_entry = str(file_list[0])
        self._v2_resolved = resolve(self._v2_entry, self.yaml_loader)
        return copy.deepcopy(self._v2_resolved.native)


    def _load_variable_config_dict(self, config_dict):
        """Apply the typed programmatic overrides when resolving a run file."""
        if '_v2_entry' in self.__dict__ and config_dict:
            if set(config_dict) != {'overrides'} or not isinstance(config_dict['overrides'], dict):
                raise ValueError('V2 config_dict requires typed overrides')
            from .v2 import resolve
            self._v2_api_overrides = copy.deepcopy(config_dict['overrides'])
            self._v2_resolved = resolve(self._v2_entry, self.yaml_loader, self._v2_api_overrides)
            return copy.deepcopy(self._v2_resolved.native)


        return super()._load_variable_config_dict(config_dict)

    def _load_cmd_line(self):
        """Prevent competing command-line and programmatic overrides."""
        values = super()._load_cmd_line()
        if '_v2_entry' in self.__dict__ and values:
            from .v2 import resolve
            writes = copy.deepcopy(getattr(self, '_v2_api_overrides', {}))
            if set(writes) & set(values):
                raise ValueError('V2 multiple CLI/API override writers')
            writes.update(values)
            self._v2_resolved = resolve(self._v2_entry, self.yaml_loader, writes)
            return copy.deepcopy(self._v2_resolved.native)


        return values


    @property
    def config_provenance(self):
        """Describe the inputs that produced the resolved configuration.

        Returns:
            dict: File and override metadata, or an empty mapping when unresolved.
        """
        if '_v2_resolved' in self.__dict__:
            return self._v2_resolved.provenance()
        return {}


    def _convert_config_dict(self, config_dict):
        """Convert literal configuration values without executing expressions."""
        # RecBole 1.0.1 eval(param) can resolve a field such as
        # "value" to a previous local value, corrupting child validation labels.
        for key, param in config_dict.items():
            if not isinstance(param, str):
                continue
            if param.lower() in ('true', 'false'):
                parsed = param.lower() == 'true'
            else:
                try:
                    parsed = ast.literal_eval(param)
                except (ValueError, SyntaxError):
                    continue
            if parsed is None or isinstance(parsed, (bool, int, float, str, list, tuple, dict)):
                config_dict[key] = parsed
        return config_dict

    def __init__(self, model=None, dataset=None, config_file_list=None, config_dict=None):
        """Initialize MCConfig with the arguments documented on the class."""
        super(MCConfig, self).__init__(model, dataset, config_file_list, copy.deepcopy(config_dict))
        if '_v2_resolved' in self.__dict__:
            expected = self._v2_resolved.native
            protocol = self._v2_resolved.owners.get('experiment')
            if protocol:
                from .experiment import apply_root_validation
                apply_root_validation(self, protocol['root_validation'])
            if any(self.final_config_dict[key] != expected[key] for key in ('model', 'dataset')):
                raise ValueError('V2 model/dataset selectors belong to run; use typed run overrides')
            # RecBole redirects its sample dataset name to an internal directory.
            # V2 always uses the data root selected by the run.
            self.final_config_dict['data_path'] = os.path.join(expected['data_path'], expected['dataset'])
        if '_v2_resolved' in self.__dict__ and self['device'].type == 'cpu':
            self.final_config_dict['use_gpu'] = False
        from .missing import criteria_missing_policy
        policy = criteria_missing_policy(self.final_config_dict)
        for key in ('criteria_missing_strategy', 'criteria_missing_values'):
            self.final_config_dict[key] = policy[key]
        from .cold_start import cold_start_policy
        cold = cold_start_policy(self.final_config_dict)
        self.final_config_dict['cold_start_strategy'] = cold['evaluation_strategy']
        self.final_config_dict['_cold_start_contract'] = cold
        self.final_config_dict.setdefault('deduplicate_interactions', True)
        if type(self.final_config_dict['deduplicate_interactions']) is not bool:
            raise ValueError('deduplicate_interactions must be a bool')
        self.final_config_dict.setdefault('cv_protocol', 'inner_valid')
        self.final_config_dict.setdefault('cv_valid_ratio', 0.10)
        validate_cv_protocol(self)


        if config_file_list:
            self.config_file_name = config_file_list[0]
        # add config from general model file
        if 'GENERAL_MODEL' in self.variable_config_dict:
            self._general_model_config_dict(self.variable_config_dict['GENERAL_MODEL'])

    def get(self, key, default=None):
        """Read a final configuration field, preserving an explicitly stored null.

        Args:
            key (str): Native setting name.
            default (object or None): Value returned when the key is absent. Default is None.

        Returns:
            object: Stored value or the supplied fallback for an absent key.
        """
        return self.final_config_dict.get(key, default)

    def __setitem__(self, key, value):
        """Check jointly constrained cold and missing policies before updating settings."""
        if (isinstance(key, str) and key in ('cold_start_strategy', 'criteria_missing_strategy')
                and 'final_config_dict' in self.__dict__):
            from .cold_start import cold_start_policy
            candidate = dict(self.final_config_dict)
            candidate[key] = value
            contract = cold_start_policy(candidate)
            # Atomic compatibility check; never silently change either policy.
            self.final_config_dict[key] = value
            self.final_config_dict['_cold_start_contract'] = contract
            return
        return super().__setitem__(key, value)

    def _init_parameters_category(self):
        """Group argument names for configuration logging."""
        self.parameters = dict()
        self.parameters['General'] = general_arguments
        self.parameters['Training'] = training_arguments
        self.parameters['Evaluation'] = evaluation_arguments
        self.parameters['Dataset'] = dataset_arguments
        self.parameters['Multi-Criteria Ranking'] = mcranking_arguments

    def _get_model_and_dataset(self, model, dataset):
        """Resolve the model class, its name and the dataset selector."""
        if model is None:
            try:
                model = self.external_config_dict['model']
            except KeyError:
                raise KeyError(
                    'model need to be specified in at least one of the these ways: '
                    '[model variable, config file, config dict, command line] '
                )
        if not isinstance(model, str):
            final_model_class = model
            final_model = model.__name__
        else:
            final_model = model
            final_model_class = get_model(final_model)

        if dataset is None:
            try:
                final_dataset = self.external_config_dict['dataset']
            except KeyError:
                raise KeyError(
                    'dataset need to be specified in at least one of the these ways: '
                    '[dataset variable, config file, config dict, command line] '
                )
        else:
            final_dataset = dataset

        return final_model, final_model_class, final_dataset

    def _set_train_neg_sample_args(self):
        """Translate a sampling distribution or null into the native training policy."""
        neg_sampling = self.final_config_dict['neg_sampling']
        if neg_sampling is None:  # this is for labeled data (explicit rating)
            self.final_config_dict['train_neg_sample_args'] = {'strategy': 'none'}
        else:
            if not isinstance(neg_sampling, dict):
                raise ValueError(f"neg_sampling:[{neg_sampling}] should be a dict.")
            if len(neg_sampling) > 1:
                raise ValueError(f"the len of neg_sampling [{neg_sampling}] should be 1.")

            distribution = list(neg_sampling.keys())[0]
            sample_num = neg_sampling[distribution]
            if distribution not in ['uniform', 'popularity']:
                raise ValueError(f"The distribution [{distribution}] of neg_sampling "
                                 f"should in ['uniform', 'popularity']")

            self.final_config_dict['train_neg_sample_args'] = {
                'strategy': 'by',
                'by': sample_num,
                'distribution': distribution
            }

    def __str__(self):
        """Format the object for display."""
        args_info = '\n'
        args_info += f"model = {self.__getattr__('model')} \n"
        args_info += f"dataset = {self.__getattr__('dataset')} \n\n"

        for category in self.parameters:
            args_info += set_color(category + ' Hyper Parameters:\n', 'pink')
            args_info += '\n'.join([(set_color("{}", 'cyan') + " =" + set_color(" {}", 'yellow')).format(arg, value)
                                    for arg, value in self.final_config_dict.items()
                                    if arg in self.parameters[category]])
            args_info += '\n\n'

        args_info += set_color('Other Hyper Parameters: \n', 'pink')
        args_info += '\n'.join([
            (set_color("{}", 'cyan') + " = " + set_color("{}", 'yellow')).format(arg, value)
            for arg, value in self.final_config_dict.items()
            if arg not in {
                _ for args in self.parameters.values() for _ in args
            }.union({'model', 'dataset', 'config_files'})
        ])
        args_info += '\n\n'
        return args_info

    def _general_model_config_dict(self, general_model_name):
        """Read optional property defaults for a general model if present."""
        current_path = os.path.dirname(os.path.realpath(__file__))
        model_yaml_file = os.path.join(current_path, '../properties/model/' + general_model_name + '.yaml')

        if os.path.isfile(model_yaml_file):
            config_dict = self._update_internal_config_dict(model_yaml_file)
        else:
            config_dict = {}

        return config_dict
