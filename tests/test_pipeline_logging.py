import logging

import numpy as np

from src.eval.pipelines import make_registry


def _fit(log_every):
    rng = np.random.RandomState(0)
    X = rng.randn(40, 3, 160).astype(np.float32)
    y = np.array([0, 1] * 20)
    pipe = make_registry(epochs=4, device="cpu", log_every=log_every)["eegnet"](0)
    pipe.fit(X[:30], y[:30], X[30:], y[30:])


def test_epoch_progress_is_logged_every_k_epochs(caplog):
    with caplog.at_level(logging.INFO, logger="src.eval.pipelines"):
        _fit(2)
    text = caplog.text
    assert "epoch 2/4" in text and "epoch 4/4" in text and "epoch 1/4" not in text
    for token in ("train_loss", "val_loss", "val_acc"):
        assert token in text
    assert "best epoch" in text.lower()


def test_logging_is_off_by_default(caplog):
    with caplog.at_level(logging.INFO, logger="src.eval.pipelines"):
        _fit(0)
    assert "epoch" not in caplog.text.lower()
