from pathlib import Path

import model
import pytest
import torch
from torchaudio.models import Wav2Vec2Model, wav2vec2_model

from lyrical.align import emissions

CONV_LAYERS = [(16, 10, 5)] + [(16, 3, 2)] * 4 + [(16, 2, 2)] * 2


def tiny_wav2vec2() -> Wav2Vec2Model:

    return wav2vec2_model(
        extractor_mode="group_norm",
        extractor_conv_layer_config=CONV_LAYERS,
        extractor_conv_bias=False,
        encoder_embed_dim=32,
        encoder_projection_dropout=0.0,
        encoder_pos_conv_kernel=16,
        encoder_pos_conv_groups=2,
        encoder_num_layers=2,
        encoder_num_heads=2,
        encoder_attention_dropout=0.0,
        encoder_ff_interm_features=64,
        encoder_ff_interm_dropout=0.0,
        encoder_dropout=0.0,
        encoder_layer_norm_first=False,
        encoder_layer_drop=0.0,
        aux_num_out=28,
    )


class FakeWrapper(torch.nn.Module):
    def __init__(self) -> None:

        super().__init__()
        self.model = tiny_wav2vec2()


@pytest.fixture
def fake_load_model(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(model, "load_model", lambda device: FakeWrapper().eval())


def test_freeze_cnn_freezes_only_the_feature_extractor() -> None:

    m = tiny_wav2vec2()
    model.freeze_cnn(m)

    assert all(not p.requires_grad for p in m.feature_extractor.parameters())
    assert all(p.requires_grad for p in m.encoder.parameters())
    assert m.aux is not None
    assert all(p.requires_grad for p in m.aux.parameters())


def test_count_parameters_counts_numbers_not_tensors() -> None:

    layer = torch.nn.Linear(3, 2)
    assert model.count_parameters(layer) == (8, 8)

    layer.bias.requires_grad_(False)
    assert model.count_parameters(layer) == (6, 8)


@pytest.mark.usefixtures("fake_load_model")
def test_load_for_training_returns_inner_model_in_train_mode_with_cnn_frozen() -> None:

    m = model.load_for_training("cpu")

    assert isinstance(m, Wav2Vec2Model)
    assert m.training
    assert all(not p.requires_grad for p in m.feature_extractor.parameters())


def test_forward_log_probs_gives_float32_log_probs_and_lengths_per_clip() -> None:

    m = tiny_wav2vec2().eval()
    waveforms = torch.randn(2, 32000)
    log_probs, frame_lengths = model.forward_log_probs(m, waveforms, torch.tensor([32000, 24000]))

    assert log_probs.shape == (2, 99, 28)
    assert log_probs.dtype == torch.float32
    assert torch.allclose(log_probs.exp().sum(-1), torch.ones(2, 99), atol=1e-4)
    assert frame_lengths.tolist() == [99, 74]


def test_checkpoint_round_trip_loads_weights_into_wrapper_for_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setattr(emissions, "load_model", lambda device: FakeWrapper())
    trained = tiny_wav2vec2()
    path = tmp_path / "runs" / "1h" / "last.pt"
    model.save_checkpoint(trained, path)

    wrapper = emissions.load_checkpoint(path, "cpu")

    assert not wrapper.training
    assert isinstance(wrapper.model, Wav2Vec2Model)
    loaded = wrapper.model.state_dict()
    for name, weight in trained.state_dict().items():
        assert torch.equal(loaded[name], weight), name
