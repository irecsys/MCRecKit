MCRecKit 2.1.0
==============

Multi-criteria recommendations
------------------------------

Start with a run descriptor under ``config/run/``. Use
:func:`mcreckit.config.v2.resolve` to inspect its component settings
and :class:`mcreckit.config.configurator.MCConfig` to construct
the configuration used for training. The following example reads a
recipe from the project root without fitting a model.

.. code-block:: text

   from mcreckit.config.v2 import resolve

   spec = resolve("config/run/itm_IndNeuMF.yaml")
   print(spec.native["model"])
   print(spec.effective_schedule)

For command line usage, start with :mod:`run_config`. For the model classes and the IndAE predictor, see the prediction and ranking reference below.
The data modules describe preprocessing and fold construction.
The evaluation modules expose the relevance rule and candidate order.

.. toctree::
   :maxdepth: 1
   :caption: Entry point and configuration

   api/run_config
   api/mcreckit
   api/mcreckit.config
   api/mcreckit.config.cold_start
   api/mcreckit.config.configurator
   api/mcreckit.config.cv
   api/mcreckit.config.experiment
   api/mcreckit.config.fields
   api/mcreckit.config.missing
   api/mcreckit.config.v2

.. toctree::
   :maxdepth: 1
   :caption: Prediction and ranking

   api/mcreckit.model
   api/mcreckit.model.abstract_recommender
   api/mcreckit.model.general_recommender
   api/mcreckit.model.general_recommender.ae
   api/mcreckit.model.multi_criteria_recommender
   api/mcreckit.model.multi_criteria_recommender.combrp
   api/mcreckit.model.multi_criteria_recommender.criteriarp
   api/mcreckit.model.multi_criteria_recommender.criteriasort
   api/mcreckit.model.multi_criteria_recommender.hybridrp
   api/mcreckit.model.multi_criteria_recommender.jointrp
   api/mcreckit.model.multi_criteria_recommender.mctf
   api/mcreckit.model.multi_criteria_recommender.moneumf
   api/mcreckit.model.multi_criteria_recommender.omomany
   api/mcreckit.model.multi_criteria_recommender.overallrp
   api/mcreckit.model.pareto_sort
   api/mcreckit.model.ranking_utils

.. toctree::
   :maxdepth: 1
   :caption: Data and sampling

   api/mcreckit.data
   api/mcreckit.data.cold_views
   api/mcreckit.data.coverage
   api/mcreckit.data.dataloader
   api/mcreckit.data.dataloader.general_dataloader
   api/mcreckit.data.dataloader.user_rating_dataloader
   api/mcreckit.data.dataset
   api/mcreckit.data.dataset.cleaning
   api/mcreckit.data.dataset.mcdataset
   api/mcreckit.data.dataset.multi_criteria_dataset
   api/mcreckit.data.dataset.positive_loo
   api/mcreckit.data.utils
   api/mcreckit.sampler
   api/mcreckit.sampler.sampler

.. toctree::
   :maxdepth: 1
   :caption: Training and evaluation

   api/mcreckit.trainer
   api/mcreckit.trainer.ae_trainer
   api/mcreckit.trainer.trainer
   api/mcreckit.evaluator
   api/mcreckit.cold_evaluation
   api/mcreckit.cold_prediction
   api/mcreckit.criterion_metrics
   api/mcreckit.divergence
   api/mcreckit.final_ranking

.. toctree::
   :maxdepth: 1
   :caption: Logging, checkpoints and utilities

   api/mcreckit.utils
   api/mcreckit.utils.argument_list
   api/mcreckit.utils.checkpoint
   api/mcreckit.utils.checkpoint_io
   api/mcreckit.utils.enum_type
   api/mcreckit.utils.logger
   api/mcreckit.utils.metric_aggregation
   api/mcreckit.utils.run_status
   api/mcreckit.utils.utils
   api/mcreckit.utils.validation
   api/mcreckit.utils.workflow_tools
