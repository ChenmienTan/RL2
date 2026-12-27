from typing import Dict, Any, Sequence, Optional
from omegaconf import OmegaConf, DictConfig
import json
import os
import re
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import wandb
from RL2.workers import Worker
from RL2.utils.preemption import get_preemption_handler


_CHECKPOINT_COMPLETE_FILE = "checkpoint_complete.json"
_CHECKPOINT_DIR_PATTERN = re.compile(r"step(\d+)")


def _checkpoint_step(path: str) -> Optional[int]:
    name = os.path.basename(os.path.normpath(path))
    match = _CHECKPOINT_DIR_PATTERN.fullmatch(name)
    return int(match.group(1)) if match is not None else None


def is_checkpoint_complete(checkpoint_dir: str) -> bool:
    return os.path.isfile(
        os.path.join(checkpoint_dir, _CHECKPOINT_COMPLETE_FILE)
    )


def find_latest_checkpoint(save_dir: str) -> Optional[str]:

    if not os.path.isdir(save_dir):
        return None

    candidates = []
    for name in os.listdir(save_dir):
        path = os.path.join(save_dir, name)
        step = _checkpoint_step(name)
        if os.path.isdir(path) and step is not None:
            candidates.append((step, path))

    if not candidates:
        return None

    complete = [
        (step, path)
        for step, path in candidates
        if is_checkpoint_complete(path)
    ]
    if complete:
        return max(complete)[1]

    # Backward compatibility for checkpoints saved before completion markers.
    legacy = [
        (step, path)
        for step, path in candidates
        if os.path.isfile(os.path.join(path, "trainer", ".metadata"))
    ]
    return max(legacy)[1] if legacy else None


def _write_checkpoint_complete(save_dir: str, step: int):

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, _CHECKPOINT_COMPLETE_FILE)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"step": step}, f)
    os.replace(tmp_path, path)


class Trainer:
    
    def __init__(self, config: DictConfig):
        
        OmegaConf.resolve(config)

        self.preemption = get_preemption_handler()
        self.preemption.install()

        self.load_dir = config.trainer.load_ckpt_from
        if self.load_dir == "latest":
            self.load_dir = find_latest_checkpoint(
                config.trainer.save_dir
            )
        if self.load_dir is not None:
            if hasattr(config, "actor"):
                config.actor.model_name = f"{self.load_dir}/actor/model"
            if hasattr(config, "critic"):
                config.critic.model_name = f"{self.load_dir}/critic/model"
            if hasattr(config, "rollout"):
                config.rollout.server_args.model_path = f"{self.load_dir}/actor/model"
        
        self.config = config

        if dist.get_rank() == 0:
            print(OmegaConf.to_yaml(config))
            if config.trainer.use_wandb:
                wandb.init(
                    project=config.trainer.project,
                    name=config.trainer.experiment_name,
                    config=OmegaConf.to_container(config)
                )
            else:
                wandb.log = lambda *args, **kwargs: None

    def _get_ckpt(self, step: int) -> Dict[str, Any]:

        ckpt = {"step": step}
        if dist.get_rank() == 0:
            ckpt["dataloader"] = self.train_dataloader.state_dict()
        return ckpt

    def _save_rollout_buffer(self, checkpoint_dir: str):

        rollout = getattr(self, "rollout", None)
        if rollout is None or dist.get_rank() != 0:
            return
        if not getattr(rollout.config.train, "partial_rollout", False):
            return

        os.makedirs(checkpoint_dir, exist_ok=True)
        path = os.path.join(checkpoint_dir, "rollout_buffer.json")
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(rollout.state_dict(), f, ensure_ascii=False)
        os.replace(tmp_path, path)

    def _load_rollout_buffer(self):

        rollout = getattr(self, "rollout", None)
        if rollout is None or dist.get_rank() != 0:
            return
        if not getattr(rollout.config.train, "partial_rollout", False):
            return

        path = os.path.join(
            self.load_dir, "trainer", "rollout_buffer.json"
        )
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            rollout.load_state_dict(json.load(f))

    def load_ckpt(self, workers: Sequence[Worker]) -> int:

        if self.load_dir is None:
            return 0
        for worker in workers:
            worker_name = "actor" if "Actor" in worker.__class__.__name__ else "critic"
            worker.load_ckpt(f"{self.load_dir}/{worker_name}/optimizer_scheduler")

        ckpt = self._get_ckpt(0)
        dcp.load(ckpt, checkpoint_id=f"{self.load_dir}/trainer")
        if dist.get_rank() == 0:
            self.train_dataloader.load_state_dict(ckpt["dataloader"])
        self._load_rollout_buffer()
        return ckpt["step"]

    def _preemption_requested(self) -> bool:

        handler = getattr(self, "preemption", None)
        requested = bool(handler.requested) if handler is not None else False

        if dist.is_available() and dist.is_initialized():
            device = (
                torch.device("cuda", torch.cuda.current_device())
                if dist.get_backend() == "nccl"
                else torch.device("cpu")
            )
            flag = torch.tensor([int(requested)], dtype=torch.int32, device=device)
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            requested = bool(flag.item())

        return requested

    def _handle_preemption(
        self,
        workers: Sequence[Worker],
        step: int,
        saved: bool
    ) -> bool:

        if not self._preemption_requested():
            return False

        if not saved:
            self.save_ckpt(workers, step, force=True)

        if dist.get_rank() == 0:
            signal_num = getattr(self.preemption, "received_signal", None)
            signal_msg = f" (signal {signal_num})" if signal_num is not None else ""
            print(
                f"Preemption requested{signal_msg}; saved checkpoint at "
                f"step {step} and exiting.",
                flush=True
            )
        return True

    def save_ckpt(
        self,
        workers: Sequence[Worker],
        step: int,
        force: bool = False
    ) -> bool:

        if not force and (
            self.config.trainer.save_freq is None
            or step % self.config.trainer.save_freq != 0
        ):
            return False

        save_dir = f"{self.config.trainer.save_dir}/step{step}"
        os.makedirs(save_dir, exist_ok=True)
        rank = dist.get_rank()
        if rank == 0:
            marker_path = os.path.join(save_dir, _CHECKPOINT_COMPLETE_FILE)
            if os.path.exists(marker_path):
                os.remove(marker_path)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

        for worker in workers:
            worker_name = "actor" if "Actor" in worker.__class__.__name__ else "critic"
            worker.save_ckpt(f"{save_dir}/{worker_name}")

        dcp.save(
            self._get_ckpt(step),
            checkpoint_id=f"{save_dir}/trainer"
        )
        self._save_rollout_buffer(f"{save_dir}/trainer")
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if rank == 0:
            _write_checkpoint_complete(save_dir, step)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return True

    def save_model(self, workers: Sequence[Worker]):

        save_dir = self.config.trainer.save_dir
        if self.config.trainer.save_freq is not None:
            save_dir += "/latest"
        
        for worker in workers:
            worker_name = "actor" if "Actor" in worker.__class__.__name__ else "critic"
            worker.save_model(f"{save_dir}/{worker_name}")