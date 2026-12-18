"""Training loop: rounds of predictor training, each followed by imputation and evaluation."""

import json
import logging
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from omegaconf import OmegaConf

from src import distributed
from src.data import BatchLoader
from src.loss import PathMatchingLoss
from src.sampler import imputation_errors, impute
from src.schedules import Schedules

log = logging.getLogger(__name__)


@dataclass
class Task:
    """What a modality plugs into the generic loop.

    build_datasets(cfg) -> (splits, meta)
        splits: dict of ImputationDataset; "train" is fitted, every split is imputed and scored
    build_model(cfg, schedules, meta) -> CAHMD
    cont_scale: factor converting continuous errors to the reported unit
    evaluate(cfg, meta, dataset, x_cont, x_disc, split, tag, final, device, out_dir) -> dict
        optional modality-specific metrics and figures for one imputed split
    """

    build_datasets: Callable
    build_model: Callable
    cont_scale: float = 1.0
    evaluate: Optional[Callable] = None


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _device(cfg):
    if not torch.cuda.is_available() or str(cfg.device) == "cpu":
        return torch.device("cpu")
    if distributed.world_size() > 1:
        return torch.device(f"cuda:{distributed.local_rank()}")
    return torch.device(str(cfg.device))


def _cosine_warmup(optimizer, total_steps, warmup_ratio):
    warmup = int(warmup_ratio * total_steps)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _format(metrics):
    return ", ".join(f"{name.upper()} {value:.4f}" for name, value in metrics.items())


class Trainer:
    def __init__(self, cfg, task):
        self.cfg, self.task = cfg, task
        if cfg.train.method not in {"gating", "em"}:
            raise ValueError(f"Unknown train.method: {cfg.train.method} (use: gating | em)")
        self.main = distributed.is_main()
        self.device = _device(cfg)
        self.out_dir = Path(cfg.output_dir)
        _seed_everything(int(cfg.seed) + distributed.rank())
        if self.device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            torch.backends.cudnn.benchmark = True

        if self.main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(cfg, self.out_dir / "config.yaml", resolve=True)
            self.splits, self.meta = task.build_datasets(cfg)
        self._barrier()
        if not self.main:
            self.splits, self.meta = task.build_datasets(cfg)
        self.train_set = self.splits["train"]

        schedules = Schedules(**cfg.diffusion)
        self.model = task.build_model(cfg, schedules, self.meta).to(self.device)
        self.loss_fn = PathMatchingLoss(self.model.schedules, **cfg.loss)
        if cfg.train.compile:
            self.model.denoise = torch.compile(self.model.denoise)
        self.train_model = self.model
        if distributed.active():
            self.train_model = torch.nn.parallel.DistributedDataParallel(
                self.model, device_ids=[self.device.index], broadcast_buffers=False
            )

        self.completed = None  # EM: training data completed by the latest E-step
        self.train_seconds = 0.0
        self.start_round = 0
        self.checkpoint_path = self.out_dir / "checkpoint.pt"
        if (cfg.train.resume or cfg.eval_only) and self.checkpoint_path.exists():
            self._load_checkpoint()
        elif cfg.eval_only:
            raise FileNotFoundError(f"eval_only=true needs a checkpoint at {self.checkpoint_path}")

        if self.main:
            n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            sizes = ", ".join(f"{name} {len(dataset)}" for name, dataset in self.splits.items())
            log.info(
                "rows: %s | n_cont=%d n_disc=%d | %.2fM trainable parameters | output: %s",
                sizes, self.model.n_cont, self.model.n_disc, n_params / 1e6, self.out_dir,
            )

    def _barrier(self):
        if distributed.active():
            torch.distributed.barrier()

    def _load_checkpoint(self):
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.completed = state.get("completed")
        self.train_seconds = float(state.get("train_seconds", 0.0))
        self.start_round = int(state["round"]) + 1
        if self.main:
            log.info("resumed from %s (round %d done)", self.checkpoint_path, self.start_round)

    def _save_checkpoint(self, round_idx):
        state = {
            "round": round_idx,
            "model": self.model.state_dict(),
            "completed": self.completed,
            "train_seconds": self.train_seconds,
        }
        tmp_path = self.checkpoint_path.with_suffix(".tmp")
        torch.save(state, tmp_path)
        tmp_path.replace(self.checkpoint_path)

    def fit(self):
        cfg = self.cfg
        rounds = int(cfg.train.rounds)
        if cfg.eval_only:
            return self._finish(self.evaluate(self.start_round - 1, final=True))
        results_path = self.out_dir / "results.json"
        if self.start_round >= rounds and results_path.exists():
            if self.main:
                log.info("all %d rounds are done | results: %s", rounds, results_path)
            return json.loads(results_path.read_text())

        results = None
        for round_idx in range(self.start_round, rounds):
            self.train_round(round_idx)
            results = self.evaluate(round_idx, final=round_idx == rounds - 1)
            if self.main and cfg.train.checkpoint:
                self._save_checkpoint(round_idx)
        if results is None:
            results = self.evaluate(rounds - 1, final=True)
        return self._finish(results)

    def train_round(self, round_idx):
        """Train the predictor on the incomplete data (gating) or on the completed data (EM)."""
        cfg = self.cfg
        tensors = self.completed if self.completed is not None else self.train_set.tensors()
        loader = BatchLoader(tensors, cfg.data.batch_size, seed=cfg.seed, device=self.device)
        schedule_epochs = int(cfg.train.epochs)
        stop_epoch = cfg.train.get("stop_epoch")
        epochs = schedule_epochs if stop_epoch is None else min(schedule_epochs, int(stop_epoch))
        if epochs < 1:
            raise ValueError("Training requires at least one epoch per round")
        total_steps = len(loader) * epochs
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, fused=self.device.type == "cuda"
        )
        scheduler = _cosine_warmup(optimizer, len(loader) * schedule_epochs, cfg.train.warmup_ratio)
        autocast = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cfg.train.precision == "bf16")
        log_every = max(1, total_steps // int(cfg.train.logs_per_round))

        self.model.train()
        start = time.perf_counter()
        step = 0
        for epoch in range(epochs):
            for batch in loader.epoch(round_idx * epochs + epoch):
                batch = {name: tensor.to(self.device, non_blocking=True) for name, tensor in batch.items()}
                with autocast:
                    loss, parts = self.loss_fn(self.train_model(**batch))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip)
                optimizer.step()
                scheduler.step()
                step += 1
                if self.main and (step % log_every == 0 or step == total_steps):
                    log.info(
                        "round %d/%d step %d/%d | loss %.4f (cont %.4f, disc %.4f) | %.1f it/s",
                        round_idx + 1, cfg.train.rounds, step, total_steps, loss.item(),
                        parts["cont"].item(), parts["disc"].item(), step / (time.perf_counter() - start),
                    )
        self.train_seconds += time.perf_counter() - start

    def evaluate(self, round_idx, final):
        """Impute every split (train = in-sample, others = out-of-sample) and score the missing entries."""
        cfg = self.cfg
        results = {"round": round_idx + 1}
        for split, dataset in self.splits.items():
            start = time.perf_counter()
            x_cont, x_disc = impute(self.model, dataset, self.device, bf16=cfg.train.precision == "bf16", **cfg.sampler)
            seconds = time.perf_counter() - start
            if split == "train" and cfg.train.method == "em":
                if not cfg.eval_only:
                    self.train_seconds += seconds  # the E-step is part of EM training
                self.completed = {"x_cont": x_cont, "x_disc": x_disc}
                if dataset.group_ids is not None:
                    self.completed["group_ids"] = dataset.group_ids
            if not self.main:
                continue
            metrics = imputation_errors(x_cont, x_disc, dataset, self.task.cont_scale)
            if self.task.evaluate is not None:
                metrics.update(
                    self.task.evaluate(
                        cfg, self.meta, dataset, x_cont, x_disc, split=split, tag=f"round{round_idx + 1}_{split}",
                        final=final, device=self.device, out_dir=self.out_dir,
                    )
                )
            results[split] = metrics
            results[f"{split}_impute_seconds"] = seconds
            if final and cfg.eval.save_imputed:
                torch.save({"x_cont": x_cont, "x_disc": x_disc}, self.out_dir / f"imputed_{split}.pt")
            log.info("round %d %-5s | %s", round_idx + 1, split, _format(metrics))
        results["train_seconds"] = self.train_seconds
        if self.main:
            with open(self.out_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(results) + "\n")
        self._barrier()
        return results

    def _finish(self, results):
        if self.main:
            (self.out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            log.info("done | results: %s", self.out_dir / "results.json")
        return results


def run(cfg, task):
    """Entry point shared by the task scripts."""
    logging.basicConfig(
        level=logging.INFO if distributed.is_main() else logging.WARNING,
        format="[%(asctime)s] %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    distributed.init()
    try:
        return Trainer(cfg, task).fit()
    finally:
        distributed.cleanup()
