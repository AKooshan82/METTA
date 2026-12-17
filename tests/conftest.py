"""Numerical tests can run without simulator/HuggingFace installations.

The `isolated_policy` harness substitutes only HF's configuration/output/base
containers, not any TTT/agent/Torch mathematical code. It is NOT an integration
check of transformers; experiments/preflight.py checks the real imports instead.
"""
from pathlib import Path
import ast
import importlib.util
import logging
import sys
import types
import torch
from torch import nn
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'pointmaze'))
torch.set_num_threads(1)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ContainerConfig:
    def __init__(self, **kwargs):
        self.output_hidden_states = False
        self.use_return_dict = True
        for k, v in kwargs.items():
            setattr(self, k, v)


class ContainerModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def post_init(self):
        self.apply(self._init_weights)

    @property
    def device(self):
        return next(self.parameters()).device


class ContainerOutput:
    def __getitem__(self, key):
        if isinstance(key, str):
            return getattr(self, key)
        return [v for v in vars(self).values() if v is not None][key]


def load_isolated_ttt(path, name='isolated_ttt'):
    source = ast.parse(Path(path).read_text())
    source.body = [n for n in source.body if not (
        isinstance(n, ast.ImportFrom) and n.module.startswith('transformers'))]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    logger = logging.getLogger(name)
    logger.warning_once = logger.warning
    module.__dict__.update(
        PretrainedConfig=ContainerConfig, PreTrainedModel=ContainerModel,
        ModelOutput=ContainerOutput, BaseModelOutputWithPast=ContainerOutput,
        CausalLMOutputWithPast=ContainerOutput,
        ACT2FN={'silu': nn.functional.silu, 'gelu': nn.functional.gelu},
        is_causal_conv1d_available=lambda: False,
        logging=types.SimpleNamespace(get_logger=lambda _: logger))
    sys.modules[name] = module
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module


def load_isolated_policy(folder):
    ttt = load_isolated_ttt(Path(folder)/'ttt.py')
    sys.modules['ttt'] = ttt
    # Backend imports are real Torch modules, never substituted.
    backend_path = Path(folder)/'memory_backends.py'
    if backend_path.exists():
        load_module(backend_path, 'memory_backends')
    agent = load_module(Path(folder)/'agent.py', 'isolated_agent')
    return ttt, agent


@pytest.fixture(params=['clean_code', 'pointmaze'])
def isolated_policy(request):
    return load_isolated_policy(ROOT/request.param)
