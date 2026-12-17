"""CPU mathematical contracts. See conftest for the explicit HF-container boundary."""
import copy
import math
import numpy as np
import pytest
import torch
from torch import nn
from conftest import ROOT, load_module

backend = load_module(ROOT/'clean_code/memory_backends.py', 'test_backends')
metrics = load_module(ROOT/'pointmaze/exploration_metrics.py', 'test_metrics')


def config(ttt, kind='linear', updates=True):
    c = ttt.TTTConfig(vocab_size=1, hidden_size=16, intermediate_size=48,
                      num_hidden_layers=2, num_attention_heads=2, mini_batch_size=4,
                      ttt_layer_type=kind, use_gate=True)
    c.ttt_online_updates = updates
    return c


def make_policy(ttt, agent, **kwargs):
    return agent.TTTEpisodePolicy(config(ttt), input_dim=9, obs_dim=4,
                                  num_actions=3, num_episodes=3, **kwargs)


@pytest.mark.parametrize('length', [1, 5, 65, 129])
def test_linear_transformer_stream_and_grad(length):
    torch.manual_seed(17)
    model = backend.LinearTransformer(12, 2, 3, 24)
    x = torch.randn(2, length, 12, requires_grad=True)
    full, _ = model(x)
    state = None
    rows = []
    for t in range(length):
        row, state = model(x[:, t:t+1], state)
        rows.append(row)
    torch.testing.assert_close(full, torch.cat(rows, 1), atol=3e-6, rtol=2e-5)
    loss = full.square().mean() + full[..., 0].mean()
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    if length > 1:
        altered = x.detach().clone(); altered[:, -1] += 100
        actual, _ = model(altered)
        torch.testing.assert_close(full[:, :-1], actual[:, :-1], rtol=0, atol=0)


@pytest.mark.parametrize('length', [1, 3, 7, 19])
def test_mamba_stream_full_equivalence(length):
    torch.manual_seed(3)
    model = backend.MambaSequence(8, 2, d_state=5, d_conv=4, expand=2, backend='torch')
    x = torch.randn(2, length, 8, requires_grad=True)
    full, _ = model(x)
    cache, rows = None, []
    for t in range(length):
        out, cache = model(x[:, t:t+1], cache)
        rows.append(out)
    torch.testing.assert_close(full, torch.cat(rows, 1), atol=1e-6, rtol=1e-5)
    # Chunked state continuation includes causal convolution and selective SSM.
    cut = max(1, length//2)
    pre, cache = model(x[:, :cut])
    if cut < length:
        post, _ = model(x[:, cut:], cache)
        torch.testing.assert_close(full, torch.cat([pre, post], 1), atol=1e-6, rtol=1e-5)
    full[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
    if length > 1:
        changed = x.detach().clone(); changed[:, -1] += 20
        out, _ = model(changed)
        torch.testing.assert_close(out[:, :-1], full[:, :-1], atol=0, rtol=0)


def test_linear_cross_attention_dense_reference_and_append():
    torch.manual_seed(4)
    model = backend.LinearCrossAttention(12, 3)
    memory = torch.randn(2, 7, 12, requires_grad=True)
    query = torch.randn(2, 11, 12, requires_grad=True)
    q = backend.positive_features(model._heads(model.q_proj(query)))
    k = backend.positive_features(model._heads(model.k_proj(memory)))
    v = model._heads(model.v_proj(memory))
    weights = torch.einsum('bthd,bkhd->bhtk', q, k)
    weights /= weights.sum(-1, keepdim=True)
    ref = torch.einsum('bhtk,bkhv->bthv', weights, v).reshape_as(query)
    ref = model.out_proj(ref)
    out = model(query, memory)
    torch.testing.assert_close(ref, out, atol=3e-7, rtol=1e-5)
    state = None
    for i in range(memory.shape[1]):
        state = model.append(state, memory[:, i])
    torch.testing.assert_close(out, model.read(query, state), atol=3e-7, rtol=1e-5)
    torch.testing.assert_close(out, model(query, memory.flip(1)), atol=3e-7, rtol=1e-5)
    expected = torch.autograd.grad(ref.sum(), (query, memory), retain_graph=True)
    actual = torch.autograd.grad(out.sum(), (query, memory))
    for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=3e-5)


@pytest.mark.parametrize('kind', ['linear', 'mlp'])
def test_ttt_linear_mlp_streaming_gradient_and_fast_memory_count(isolated_policy, kind):
    ttt, _ = isolated_policy
    torch.manual_seed(7)
    model = ttt.TTTModel(config(ttt, kind))
    x = torch.randn(2, 11, 16, requires_grad=True)
    full = model(inputs_embeds=x, use_cache=False).last_hidden_state
    cache, rows = None, []
    with torch.no_grad():
        for t in range(x.shape[1]):
            out = model(inputs_embeds=x[:, t:t+1], cache_params=cache, use_cache=True)
            cache = out.cache_params
            rows.append(out.last_hidden_state)
    torch.testing.assert_close(full, torch.cat(rows, 1), atol=5e-5, rtol=1e-4)
    full[..., 0].sum().backward()
    assert torch.isfinite(x.grad).all()
    for layer in model.layers:
        assert layer.seq_modeling_block.W1.grad.abs().sum() > 0
    head_dim = 16 // 2
    per_head = head_dim*head_dim + head_dim if kind == 'linear' else 8*head_dim*head_dim+5*head_dim
    count = sum(getattr(layer.seq_modeling_block, n).numel() for layer in model.layers
                for n in ['W1','b1','W2','b2'] if hasattr(layer.seq_modeling_block,n))
    assert count == 2 * 2 * per_head


@pytest.mark.parametrize('kind', ['linear', 'mlp'])
def test_no_online_updates_equal_zero_lr_and_no_cache_mutation(isolated_policy, kind):
    ttt, _ = isolated_policy
    c = config(ttt, kind, updates=False)
    frozen = ttt.TTTModel(c)
    zc = copy.deepcopy(c); zc.ttt_online_updates=True; zc.ttt_base_lr=0.0
    zero = ttt.TTTModel(zc); zero.load_state_dict(frozen.state_dict())
    x = torch.randn(2, 9, 16, requires_grad=True)
    y = frozen(inputs_embeds=x, use_cache=False).last_hidden_state
    yz = zero(inputs_embeds=x, use_cache=False).last_hidden_state
    torch.testing.assert_close(y, yz, atol=2e-6, rtol=1e-5)
    # Earlier token changes cannot influence a later token, at fixed positions.
    other = x.detach().clone(); other[:, :5] += torch.randn_like(other[:, :5])*10
    torch.testing.assert_close(y[:, 5:], frozen(inputs_embeds=other).last_hidden_state[:, 5:], atol=0, rtol=0)
    cache = ttt.TTTCache(frozen, 2)
    before = {k:{i:v.clone() for i,v in d.items()} for k,d in cache.ttt_params_dict.items()}
    with torch.no_grad():
        rows=[]
        for t in range(x.shape[1]):
            out = frozen(inputs_embeds=x[:, t:t+1], cache_params=cache, use_cache=True)
            rows.append(out.last_hidden_state)
        torch.testing.assert_close(y, torch.cat(rows,1), atol=1e-6, rtol=1e-5)
    for key, values in before.items():
        for i, value in values.items():
            assert torch.equal(value, cache.ttt_params_dict[key][i])
    y[..., 0].sum().backward()
    assert frozen.layers[0].seq_modeling_block.W1.grad.abs().sum() > 0
    assert all(torch.isfinite(p.grad).all() for p in frozen.parameters() if p.grad is not None)


@pytest.mark.parametrize('sequence', ['ttt','gru','mamba','linear_transformer'])
def test_no_aggregator_isolation_and_episode_reset(isolated_policy, sequence):
    ttt, agent = isolated_policy
    model = make_policy(ttt, agent, sequence_model=sequence, aggregator_type='none', mamba_backend='torch')
    assert model.episode_attention is None and model.episode_attn_norm is None
    x = torch.randn(2,3,5,9); obs=torch.randn(2,3,5,4)
    y = model(x, obs).policy[0]
    altered=x.clone(); altered[:,:2] += 50
    yy = model(altered,obs).policy[0]
    torch.testing.assert_close(y[:,2],yy[:,2],atol=0,rtol=0)
    mem = model.init_episode_memory(2)
    with torch.no_grad():
        a=model.act_step(x[:,2,0],obs[:,2,0],mem,2,cache_params=None)
        mem.normal_(0,1000)
        b=model.act_step(x[:,2,0],obs[:,2,0],mem,0,cache_params=None)
    torch.testing.assert_close(a.policy[0], b.policy[0], atol=0, rtol=0)
    assert a.policy[0].shape==(2,3)



def test_task_vector_override_preserves_state_appending(isolated_policy):
    ttt, agent = isolated_policy
    if 'pointmaze' in str(getattr(agent, '__file__', '')):
        pytest.skip('Experiment 09 is a MetaWorld-only intervention probe')
    model = make_policy(ttt, agent, sequence_model='gru', aggregator_type='attn', use_state_proj=True)
    model.eval()
    x = torch.randn(2, 9)
    obs = torch.randn(2, 4)
    memory = model.init_episode_memory(2)
    override = torch.randn(2, model.hidden_size)
    with torch.no_grad():
        native = model.act_step(x, obs, memory, 0, cache_params=None)
        intervened = model.act_step(x, obs, memory, 0, cache_params=None, task_vector_override=override)
    torch.testing.assert_close(native.task_vector, intervened.task_vector)
    torch.testing.assert_close(intervened.applied_task_vector, override)
    # The intervention changes only z_task; current state is still appended by _heads.
    state_feat = model.state_proj(obs)
    expected_policy, expected_value = model._heads(override, obs)
    torch.testing.assert_close(intervened.policy[0], expected_policy[0])
    torch.testing.assert_close(intervened.policy[1], expected_policy[1])
    torch.testing.assert_close(intervened.value, expected_value)
    assert state_feat.shape == override.shape

def test_linear_aggregator_rollout_cache_equivalence(isolated_policy):
    ttt, agent = isolated_policy
    model = make_policy(ttt,agent,sequence_model='gru',aggregator_type='linear_attn')
    hidden=torch.randn(2,3,5,16)
    full=model.aggregate_full_trial(hidden)
    memory=model.init_episode_memory(2)
    with torch.no_grad():
        for e in range(3):
            for t in range(5):
                out=model.aggregate_step(memory,hidden[:,e,t],e)
                torch.testing.assert_close(out,full[:,e,t],atol=1e-6,rtol=1e-5)
            memory[:,e]=hidden[:,e,-1]
        # A newly allocated trial tensor cannot inherit projected old history.
        new_memory=memory.clone()*2
        out=model.aggregate_step(new_memory,hidden[:,2,0],2)
        ref=model.aggregate_attention(new_memory[:,:2],hidden[:,2,0])
        torch.testing.assert_close(out,ref)


def test_exploration_pre_success_and_overlap():
    layout=np.ones((5,5),int); layout[1:4,1:4]=0
    # cell coordinates (2,1), (2,2), (2,3); success on transition 2.
    path=[[-1,0],[0,0],[1,0]]
    m=metrics.path_metrics(path,layout,first_success_step=2)
    assert m['coverage_fraction']==2/9
    assert m['inclusive_coverage_fraction']==3/9
    assert m['coverage']==[1/9,2/9,2/9]
    fail=metrics.path_metrics(path,layout)
    assert fail['coverage_fraction']==3/9

    # The original PointMaze axis-slide dynamics can occasionally produce a
    # recorded coordinate whose rounded cell is a wall.  The metric must not
    # crash training or count the wall as explored; it carries the previous
    # traversable cell forward and records the invalid sample.
    wall_layout=np.ones((5,5),int); wall_layout[1:4,1:4]=0; wall_layout[1,1]=1
    wall_path=[[0,0],[-1,1],[1,0]]
    wall=metrics.path_metrics(wall_path,wall_layout)
    assert wall['invalid_cell_samples']==1
    assert wall['raw_cells'][1]==(1,1)
    assert wall['cells'][1]==wall['cells'][0]
    assert (1,1) not in wall['visited']

    j,c=metrics.overlaps({(2,1),(2,2)},{(2,1),(1,1)})
    assert j==1/3 and c==1/2
    assert metrics.overlaps({(2,1)},{(2,1)},(2,1)) == (math.nan,math.nan) or all(math.isnan(v) for v in metrics.overlaps({(2,1)},{(2,1)},(2,1)))
    with pytest.raises(ValueError): metrics.path_metrics([[np.nan,0]],layout)
    with pytest.raises(ValueError): metrics.path_metrics([[10,10]],layout)
