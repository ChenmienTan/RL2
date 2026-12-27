import json
import os
import signal

import pytest

pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("transformers")
pytest.importorskip("wandb")

from omegaconf import OmegaConf
from RL2.trainer import base as trainer_base
from RL2.trainer.base import (
    Trainer,
    _CHECKPOINT_COMPLETE_FILE,
    find_latest_checkpoint,
    is_checkpoint_complete
)
from RL2.utils.preemption import PreemptionHandler


def write_complete_marker(checkpoint_dir, step):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (checkpoint_dir / _CHECKPOINT_COMPLETE_FILE).write_text(
        json.dumps({"step": step}),
        encoding="utf-8"
    )


class FakeDataloader:

    def state_dict(self):
        return {"cursor": 0}


class FakeActor:

    def __init__(self, fail=False):
        self.fail = fail
        self.saved_paths = []

    def save_ckpt(self, path):
        self.saved_paths.append(path)
        if self.fail:
            raise RuntimeError("simulated checkpoint failure")


def test_find_latest_checkpoint_uses_numeric_step_and_skips_incomplete(tmp_path):

    write_complete_marker(tmp_path / "step2", 2)
    write_complete_marker(tmp_path / "step10", 10)
    (tmp_path / "step11").mkdir()
    (tmp_path / "step11" / "trainer").mkdir()

    assert is_checkpoint_complete(str(tmp_path / "step10"))
    assert not is_checkpoint_complete(str(tmp_path / "step11"))
    assert find_latest_checkpoint(str(tmp_path)) == str(tmp_path / "step10")


def test_find_latest_checkpoint_legacy_fallback(tmp_path):

    (tmp_path / "step1" / "trainer").mkdir(parents=True)
    (tmp_path / "step1" / "trainer" / ".metadata").write_text("legacy")
    (tmp_path / "step2").mkdir()

    assert find_latest_checkpoint(str(tmp_path)) == str(tmp_path / "step1")

    (tmp_path / "step3" / "trainer").mkdir(parents=True)
    (tmp_path / "step3" / "trainer" / ".metadata").write_text("legacy")
    assert find_latest_checkpoint(str(tmp_path)) == str(tmp_path / "step3")


def test_find_latest_checkpoint_prefers_marked_checkpoint(tmp_path):

    write_complete_marker(tmp_path / "step1", 1)
    (tmp_path / "step2" / "trainer").mkdir(parents=True)
    (tmp_path / "step2" / "trainer" / ".metadata").write_text("partial/legacy")

    assert find_latest_checkpoint(str(tmp_path)) == str(tmp_path / "step1")


def test_save_ckpt_writes_marker_last_and_removes_stale_marker_on_failure(
    tmp_path, monkeypatch
):

    monkeypatch.setattr(trainer_base.dist, "get_rank", lambda: 0)
    saved_dcp = []
    monkeypatch.setattr(
        trainer_base.dcp,
        "save",
        lambda ckpt, checkpoint_id: saved_dcp.append((ckpt["step"], checkpoint_id))
    )

    trainer = Trainer.__new__(Trainer)
    trainer.config = OmegaConf.create({
        "trainer": {"save_dir": str(tmp_path), "save_freq": 2}
    })
    trainer.train_dataloader = FakeDataloader()

    actor = FakeActor()
    assert trainer.save_ckpt([actor], 1) is False
    assert not (tmp_path / "step1").exists()

    assert trainer.save_ckpt([actor], 2) is True
    marker = tmp_path / "step2" / _CHECKPOINT_COMPLETE_FILE
    assert marker.exists()
    assert json.loads(marker.read_text(encoding="utf-8")) == {"step": 2}
    assert actor.saved_paths == [str(tmp_path / "step2" / "actor")]
    assert saved_dcp == [(2, str(tmp_path / "step2" / "trainer"))]

    with pytest.raises(RuntimeError):
        trainer.save_ckpt([FakeActor(fail=True)], 2)
    assert not marker.exists()

    trainer.config.trainer.save_freq = None
    assert trainer.save_ckpt([actor], 4, force=True) is True
    assert (tmp_path / "step4" / _CHECKPOINT_COMPLETE_FILE).exists()


def test_handle_preemption_saves_only_when_step_was_not_saved(monkeypatch):

    monkeypatch.setattr(trainer_base.dist, "get_rank", lambda: 0)

    trainer = Trainer.__new__(Trainer)
    trainer.preemption = PreemptionHandler(signals=[])
    save_calls = []

    def fake_save(workers, step, force=False):
        save_calls.append((step, force))
        return True

    trainer.save_ckpt = fake_save

    assert trainer._handle_preemption([], 1, saved=False) is False
    assert save_calls == []

    trainer.preemption.request()
    assert trainer._handle_preemption([], 2, saved=True) is True
    assert save_calls == []

    assert trainer._handle_preemption([], 3, saved=False) is True
    assert save_calls == [(3, True)]


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX signal required")
def test_preemption_handler_installs_and_restores_signal():

    previous = signal.getsignal(signal.SIGUSR1)
    handler = PreemptionHandler(signals=[signal.SIGUSR1])
    try:
        handler.install()
        os.kill(os.getpid(), signal.SIGUSR1)
        assert handler.requested
        assert handler.received_signal == signal.SIGUSR1
    finally:
        handler.restore()

    assert signal.getsignal(signal.SIGUSR1) == previous

    handler.reset()
    assert not handler.requested
    assert handler.received_signal is None