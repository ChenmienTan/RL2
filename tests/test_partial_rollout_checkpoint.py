import json
from collections import defaultdict
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("omegaconf")
pytest.importorskip("transformers")
pytest.importorskip("datasets")
pytest.importorskip("torchdata")

from omegaconf import OmegaConf
from RL2.datasets.rl import Sample, SampleGroup


def make_sample_group():
    config = OmegaConf.create({
        "responses_per_prompt": 2,
        "prompt_key": "prompt"
    })
    group = SampleGroup(config, None, {"prompt": "test"})
    for idx, sample in enumerate(group.samples):
        sample.state_text = f"state-{idx}"
        sample.action_text = f"action-{idx}"
        sample.state_dict = {
            "states": [1, 2, 3],
            "actions": [0, 1, 2],
            "action_mask": [0, 1, 1],
            "logps": [0.0, -0.1, -0.2],
            "rewards": [0.0, 0.0, 1.0]
        }
        sample.metrics["rewards"].append(1.0)
        if idx == 0:
            sample.status = Sample.Status.ABORTED
            sample.previous_action_text = "partial"
            sample.previous_response_length = 1
    return group


def test_sample_json_roundtrip_does_not_mutate():
    sample = make_sample_group().samples[0]
    original_metrics = dict(sample.metrics)

    payload = sample.to_json()

    # Serialization must not mutate the live sample (the buffer is later resumed).
    assert sample.status is Sample.Status.ABORTED
    assert isinstance(sample.metrics, defaultdict)
    assert dict(sample.metrics) == original_metrics

    restored = Sample.from_json(json.loads(json.dumps(payload)))
    assert restored.status is Sample.Status.ABORTED
    assert restored.previous_action_text == "partial"
    assert restored.previous_response_length == 1
    assert restored.state_dict == sample.state_dict
    assert isinstance(restored.metrics, defaultdict)
    assert dict(restored.metrics) == dict(sample.metrics)


def test_sample_group_json_roundtrip():
    group = make_sample_group()
    payload = json.loads(json.dumps(group.to_json()))

    restored = SampleGroup.from_json(
        payload, group.config, group.tokenizer
    )
    assert len(restored.samples) == 2
    assert restored.samples[0].status is Sample.Status.ABORTED
    assert restored.samples[1].status is Sample.Status.RUNNING
    assert restored.samples[0].state_text == "state-0"
    assert restored.samples[1].state_dict == group.samples[1].state_dict


def test_rollout_buffer_state_dict_roundtrip():
    pytest.importorskip("sglang")
    pytest.importorskip("sglang_router")
    pytest.importorskip("aiohttp")
    try:
        from RL2.workers.rollout import Rollout
    except ImportError as exc:
        pytest.skip(
            "Rollout requires a working SGLang runtime (e.g. GPU sgl_kernel): "
            f"{exc}"
        )

    rollout = Rollout.__new__(Rollout)
    rollout.config = SimpleNamespace(
        train=SimpleNamespace(partial_rollout=True)
    )
    rollout.tokenizer = None
    rollout.sample_buffer = [make_sample_group()]

    payload = json.loads(json.dumps(rollout.state_dict()))
    restored = Rollout.__new__(Rollout)
    restored.config = rollout.config
    restored.tokenizer = None
    restored.load_state_dict(payload)

    assert len(restored.sample_buffer) == 1
    group = restored.sample_buffer[0]
    assert len(group.samples) == 2
    assert group.samples[0].status is Sample.Status.ABORTED
    assert group.samples[0].state_dict["rewards"] == [0.0, 0.0, 1.0]


class _DummyRollout:

    def __init__(self):
        self.config = SimpleNamespace(
            train=SimpleNamespace(partial_rollout=True)
        )
        self.saved = {
            "sample_buffer": [{"samples": []}]
        }
        self.loaded = None

    def state_dict(self):
        return self.saved

    def load_state_dict(self, state_dict):
        self.loaded = state_dict


def test_trainer_rollout_buffer_sidecar(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    from RL2.trainer.base import Trainer

    monkeypatch.setattr("RL2.trainer.base.dist.get_rank", lambda: 0)
    trainer = Trainer.__new__(Trainer)
    trainer.rollout = _DummyRollout()

    checkpoint_dir = tmp_path / "step1" / "trainer"
    trainer._save_rollout_buffer(str(checkpoint_dir))

    path = checkpoint_dir / "rollout_buffer.json"
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == trainer.rollout.saved

    trainer.load_dir = str(tmp_path / "step1")
    trainer._load_rollout_buffer()
    assert trainer.rollout.loaded == trainer.rollout.saved