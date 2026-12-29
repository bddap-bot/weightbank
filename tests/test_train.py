from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from weightbank import data, train
from weightbank.model import Fixed, ModelConfig, Routed, Settled


@pytest.mark.parametrize("fit", [False, True])
def test_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fit: bool) -> None:
    monkeypatch.setattr(train, "BATCH", 2)
    monkeypatch.setattr(train, "CONTEXT", 16)
    monkeypatch.setattr(train, "LOG_EVERY", 2)
    monkeypatch.setattr(train, "WARMUP", 3)
    model = ModelConfig(
        2, 32, feed_forward=Routed(2, settled=Settled.ROUTER if fit else Settled.NOTHING), attention=Fixed(1, fitted=fit)
    )
    monkeypatch.setattr(train, "config", lambda name: model)
    text = torch.arange(129).byte()
    corpus = data.Corpus(text, text.flip(0), text.roll(3))
    plan = train.Plan("full", 7, 8, 0.002)
    checkpoint = tmp_path / "resume.pt"
    full = train.train_on(plan, corpus, tmp_path / "full.pt")
    if not fit:
        assert full.validation_loss == pytest.approx(5.504753589630127)
        assert full.sampled_picks_validation_loss == pytest.approx(5.509478569030762)
        assert full.held_out_loss == pytest.approx(5.400291442871094)
    save = torch.save
    with patch.object(torch, "save") as writer:
        writer.side_effect = lambda state, path: save(state, path) if state["step"] < 8 else interrupt(path)
        with pytest.raises(InterruptedError):
            train.train_on(plan, corpus, checkpoint)
    assert torch.load(checkpoint, weights_only=True)["step"] == 6
    resumed = train.train_on(plan, corpus, checkpoint)
    resumed.training_seconds = full.training_seconds
    assert full == resumed


def interrupt(path: Path) -> None:
    path.write_bytes(b"partial")
    raise InterruptedError
