"""Portable input preparation and preservation of the frozen-decoder boundary."""
import json
from pathlib import Path
import numpy as np
import pytest

from meg2text.readout import BalancedLinearReadout
from reproduction.prepare_features import prepare
from reproduction.fusion import fit_train_alpha


def test_feature_preparation_preserves_groups_and_candidate_order(tmp_path):
    words = json.loads((Path(__file__).parents[1] / 'reproduction/candidates.json').read_text())
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3,1024))
    features = tmp_path/'features.npz'
    np.savez(features,predicted_embeddings=x,target_word=np.asarray([words[0],'outside-vocabulary',words[1]]),task=np.asarray(['TIMIT']*3))
    np.save(tmp_path/'offsets.npy',np.array([0,2,3]))
    head=BalancedLinearReadout(coefficients=np.zeros((1024,50)),bias=np.arange(50.),candidate_words=words)
    head.save(tmp_path/'head.npz')
    prepare(features,tmp_path/'offsets.npy',tmp_path/'head.npz',tmp_path/'prepared')
    out=tmp_path/'prepared'
    assert np.array_equal(np.load(out/'target_rows.npy'),[[0,0,0],[1,0,2]])
    assert np.array_equal(np.load(out/'labels.npy'),[0,1])
    assert np.allclose(np.linalg.norm(np.load(out/'context.npy')[0,:2],axis=1),32)
    assert np.all(np.load(out/'context.npy')[1,1:]==0)
    assert np.array_equal(np.load(out/'base.npy'),np.tile(np.arange(50.),(2,1)))


def test_fusion_rejects_validation_fit():
    with pytest.raises(ValueError,match='TRAIN'):
        fit_train_alpha(np.zeros((50,50)),np.zeros((50,50)),np.arange(50),split='VAL')


def test_evaluation_exports_replayable_scores_without_refitting(tmp_path, monkeypatch):
    from reproduction.evaluate import main
    from meg2text.cli import main as cli
    words = json.loads((Path(__file__).parents[1] / 'reproduction/candidates.json').read_text())
    head = BalancedLinearReadout(coefficients=np.eye(50), bias=np.zeros(50), candidate_words=words)
    head.save(tmp_path / 'selected.npz')
    labels = np.tile(np.arange(50), 4)
    tasks = np.repeat(['Sherlock1', 'TIMIT', 'MOCHATIMIT', 'TheMoth'], 50)
    np.savez(tmp_path / 'test.npz', features=np.eye(50)[labels], labels=labels, tasks=tasks)
    def reject_fit(*args, **kwargs):
        raise AssertionError('TEST must not fit a readout')
    monkeypatch.setattr(BalancedLinearReadout, 'fit', reject_fit)
    main(['--method', 'e3', '--test', str(tmp_path / 'test.npz'),
          '--checkpoint', str(tmp_path / 'selected.npz'), '--output', str(tmp_path / 'output')])
    result = json.loads((tmp_path / 'output/metrics.json').read_text())
    assert result['four_corpus_mean'] == 1.0
    assert cli(['score', str(tmp_path / 'output/test-scores.npz')]) == 0


def test_t5_adapter_gradient_and_target_memory():
    torch=pytest.importorskip('torch')
    pytest.importorskip('transformers')
    from transformers import T5Config
    from transformers.models.t5.modeling_t5 import T5Stack
    from reproduction.t5_model import Adapter,weighted_nll
    torch.set_num_threads(2)
    torch.manual_seed(42)
    decoder=T5Stack(T5Config(vocab_size=52,d_model=1024,d_kv=64,d_ff=32,num_layers=1,
        num_decoder_layers=1,num_heads=16,is_decoder=True,is_encoder_decoder=False,
        use_cache=False,decoder_start_token_id=0,pad_token_id=0,eos_token_id=1)).eval().requires_grad_(False)
    trie={'decoder_start_token_id':0,'branches':[{'prefix':[],'children':list(range(2,52))}],
          'leaf_steps':[[(0,i)] for i in range(50)]}
    model=Adapter()
    x=torch.randn(2,50,1024);p=torch.tensor([0,1]);mask=torch.ones((2,50),dtype=torch.bool)
    scores=model(x,p,mask,'self',decoder,trie)
    assert torch.allclose(scores.exp().sum(1),torch.ones(2),atol=1e-5)
    changed=x.clone();changed[:,3:]+=100
    assert torch.equal(scores,model(changed,p,mask,'self',decoder,trie))
    weighted_nll(scores,torch.tensor([0,1]),torch.ones(50)).backward()
    assert all(v.grad is None for v in decoder.parameters())
    assert model.memory[1].weight.grad.abs().sum()>0
    assert model.query[1].weight.grad.abs().sum()>0
