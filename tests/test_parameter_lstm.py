import pytest
import torch

import conftest  # noqa: F401  (sets sys.path)
from src.lstm import ParameterLSTM


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_shapes_without_statics():
    model = ParameterLSTM(4, 64, 8)
    out = model(torch.randn(3, 365, 4))
    assert out.shape == (3, 365, 8)


def test_shapes_with_statics():
    model = ParameterLSTM(4, 64, 8, static_size=2)
    out = model(torch.randn(3, 365, 4), torch.randn(3, 2))
    assert out.shape == (3, 365, 8)


def test_parameter_counts():
    assert n_trainable(ParameterLSTM(4, 64, 8)) == 18440
    assert n_trainable(ParameterLSTM(4, 64, 8, static_size=2)) == 18952


def test_statics_are_repeated_along_time_and_concatenated():
    torch.manual_seed(0)
    model = ParameterLSTM(4, 16, 8, static_size=2)
    x, s = torch.randn(2, 10, 4), torch.randn(2, 2)
    manual = torch.cat([x, s[:, None, :].expand(2, 10, 2)], dim=-1)
    o, _ = model.lstm(manual)
    torch.testing.assert_close(model(x, s), model.fc(o))
    # statics change the output
    assert not torch.allclose(model(x, s), model(x, s + 1.0))


def test_default_static_size_zero_is_backward_compatible():
    torch.manual_seed(0)
    old_style = ParameterLSTM(4, 64, 8)
    sd = old_style.state_dict()
    assert sd["lstm.weight_ih_l0"].shape == (256, 4)
    new = ParameterLSTM(4, 64, 8, static_size=0)
    new.load_state_dict(sd)  # old checkpoints still load


def test_static_argument_validation():
    with pytest.raises(ValueError):
        ParameterLSTM(4, 8, 8, static_size=2)(torch.randn(2, 5, 4))
    with pytest.raises(ValueError):
        ParameterLSTM(4, 8, 8, static_size=2)(torch.randn(2, 5, 4), torch.randn(3, 2))
    with pytest.raises(ValueError):
        ParameterLSTM(4, 8, 8)(torch.randn(2, 5, 4), torch.randn(2, 2))
