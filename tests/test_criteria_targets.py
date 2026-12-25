"""actual NeuMF loss must use the criterion, not the overall rating."""
from conftest import case
import copy

import pytest
import torch
from recbole.data import Interaction
from torch.nn import functional as F

from mcreckit.config import MCConfig
from mcreckit.model.multi_criteria_recommender.criteriarp import CriteriaRP
from mcreckit.trainer.trainer import CriteriaRPTrainer


class Dataset:
    def num(self, field):return 4


@pytest.mark.parametrize('template', ['itm','opentable','yahoo13'])
def test_each_neumf_criterion_loss_reads_its_own_rating_field(tmp_path, template):
    parent=case('IndNeuMF',template,config_dict={
        'use_gpu':False,'use_tensorboard':False,'checkpoint_dir':str(tmp_path)})
    source=copy.deepcopy(parent.final_config_dict)
    source.update(source.pop('criteria_model'));source.pop('overall_model',None);source.pop('MODEL_TYPE',None)
    config=MCConfig(config_dict=source)
    model=CriteriaRP(config,Dataset())
    trainer=CriteriaRPTrainer(config,model,fold_id=0)
    interaction=Interaction({config['USER_ID_FIELD']:torch.tensor([1,2]),
        config['ITEM_ID_FIELD']:torch.tensor([1,2]),config['LABEL_FIELD']:torch.tensor([1.,1.]),
        **{label:torch.tensor([5.,5.]) for label in config['MULTI_LABEL_FIELD']}})
    for label,criterion in trainer.general_model.items():
        criterion.eval()
        prediction=criterion.predict(interaction)
        actual=criterion.calculate_loss(interaction)
        assert torch.equal(actual,F.mse_loss(prediction,interaction[label]))
        assert not torch.equal(actual,F.mse_loss(prediction,interaction[config['LABEL_FIELD']]))
        assert criterion.LABEL==label and not hasattr(criterion,'LABLE')
