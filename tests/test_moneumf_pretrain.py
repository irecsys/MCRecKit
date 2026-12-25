"""Local MONeuMF branch transfer refuses ambiguous identity/architecture."""
import copy

import numpy as np
import pytest
import torch

from mcreckit.model.multi_criteria_recommender.moneumf import MONeuMF


class Dataset:
    field2id_token = {'u': np.array(['[PAD]', 'a', 'b']),
                     'i': np.array(['[PAD]', 'x', 'y', 'z'])}

    def num(self, name):
        return len(self.field2id_token[name])


def config(mf=True, mlp=True, **updates):
    cfg = dict(USER_ID_FIELD='u', ITEM_ID_FIELD='i', NEG_PREFIX='neg_', device='cpu',
               eval_args={'mode': 'labeled'}, LABEL_FIELD='rating', MULTI_LABEL_FIELD=['food', 'service'],
               RATING_RANGE=[1, 5], sorting_algorithm=None, mf_embedding_size=3, mlp_embedding_size=2,
               mlp_hidden_size=[4, 3], dropout_prob=0., mf_train=mf, mlp_train=mlp,
               use_pretrain=False, mf_pretrain_path=None, mlp_pretrain_path=None, criteria_weights=[1, 1])
    cfg.update(updates)
    return cfg


def branch_files(tmp_path):
    models = [MONeuMF(config(True, False), Dataset()), MONeuMF(config(False, True), Dataset())]
    paths = []
    for branch, model in zip(('mf', 'mlp'), models):
        path = tmp_path / f'{branch}.pth'
        torch.save({'state_dict': model.state_dict(), 'other_parameter': model.other_parameter()}, path)
        paths.append(str(path))
    return models, paths


@pytest.mark.parametrize('mf,mlp', [(True, True), (True, False), (False, True)])
def test_pretrained_predictions_equal_branch_projection_or_their_mean(tmp_path, mf, mlp):
    originals, paths = branch_files(tmp_path)
    fused = MONeuMF(config(mf, mlp, use_pretrain=True, mf_pretrain_path=paths[0],
                          mlp_pretrain_path=paths[1]), Dataset()).eval()
    u, i = torch.tensor([1, 2]), torch.tensor([2, 3])
    outputs = [m.eval().forward(u, i) for m in originals]
    expected = (outputs[0] + outputs[1]) / 2 if mf and mlp else outputs[0 if mf else 1]
    torch.testing.assert_close(fused.forward(u, i), expected, rtol=1e-6, atol=1e-7)
    assert fused.forward(u, i).shape == (2, 2)


@pytest.mark.parametrize('field,value', [('user_tokens', ['[PAD]', 'b', 'a']),
    ('item_tokens', ['[PAD]', 'y', 'x', 'z']), ('labels', ['service', 'food']),
    ('label_field', 'different'), ('mf_embedding_size', 4), ('mlp_hidden_size', [4, 2]),
    ('schema_version', 99), ('mf_train', False)])
def test_metadata_mismatch_is_an_explicit_error_before_weight_transfer(tmp_path, field, value):
    _, paths = branch_files(tmp_path)
    payload = torch.load(paths[0], weights_only=True)
    payload['other_parameter']['pretrain_metadata'][field] = value
    torch.save(payload, paths[0])
    target = MONeuMF(config(), Dataset());target.mf_pretrain_path, target.mlp_pretrain_path = paths
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match=f'metadata mismatch: {field}'):
        target.load_pretrain()
    for key, tensor in target.state_dict().items():assert torch.equal(tensor, before[key])


@pytest.mark.parametrize('problem', ['missing_metadata', 'shape', 'nonfinite'])
def test_invalid_checkpoint_never_partially_changes_the_model(tmp_path, problem):
    _, paths = branch_files(tmp_path)
    payload = torch.load(paths[1], weights_only=True)
    if problem == 'missing_metadata':payload['other_parameter'] = {}
    elif problem == 'shape':payload['state_dict']['predict_layer.weight'] = torch.zeros(1, 1)
    else:payload['state_dict']['predict_layer.bias'][0] = float('nan')
    torch.save(payload, paths[1])
    target = MONeuMF(config(), Dataset());target.mf_pretrain_path, target.mlp_pretrain_path = paths
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ValueError, match='metadata|shape|nonfinite'):
        target.load_pretrain()
    for key, tensor in target.state_dict().items():assert torch.equal(tensor, before[key])


def test_invalid_branch_combination_and_missing_path_are_clear_errors():
    with pytest.raises(ValueError, match='at least one'):
        MONeuMF(config(False, False), Dataset())
    with pytest.raises(ValueError, match='mf_pretrain_path'):
        MONeuMF(config(use_pretrain=True), Dataset())
