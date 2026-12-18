"""Tabular datasets prepared by `tasks.tabular.prepare_data`."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import ImputationDataset

log = logging.getLogger(__name__)

INFO_DIR = Path(__file__).resolve().parent / "assets" / "info"


@dataclass
class TabularMeta:
    name: str
    cont_columns: list
    disc_columns: list
    vocab_sizes: list  # categories per discrete column
    mean: np.ndarray  # statistics of the observed training values
    scale: np.ndarray


def load_info(name):
    path = INFO_DIR / f"{name}.json"
    if not path.exists():
        known = ", ".join(sorted(p.stem for p in INFO_DIR.glob("*.json")))
        raise ValueError(f"Unknown tabular dataset: {name} (use: {known})")
    return json.loads(path.read_text())


def build_datasets(cfg):
    """Load a dataset with one of its precomputed masks (True = missing).

    Numerical columns are standardized with the mean and 2 * std of the observed
    training entries; categorical columns are mapped to integer codes.
    """
    data = cfg.data
    data_dir = Path(data.root) / data.name
    mask_dir = data_dir / "masks" / f"rate{data.ratio:g}" / str(data.mask)
    if not (data_dir / "train.csv").exists() or not mask_dir.exists():
        raise FileNotFoundError(
            f"{mask_dir} not found; run: python -m tasks.tabular.prepare_data --name {data.name} "
            f"--data-root {data.root} --masks {data.mask} --rates {data.ratio:g}"
        )

    info = load_info(data.name)
    cont_idx, disc_idx = list(info["num_col_idx"]), list(info["cat_col_idx"])
    frames = {split: pd.read_csv(data_dir / f"{split}.csv", low_memory=False) for split in ("train", "test")}
    masks = {split: np.load(mask_dir / f"{split}_mask_{data.split}.npy") for split in ("train", "test")}
    columns = frames["train"].columns
    cont_columns, disc_columns = list(columns[cont_idx]), list(columns[disc_idx])
    categories = {
        column: {category: code for code, category in enumerate(json.loads((data_dir / f"{column}_map_idx.json").read_text()))}
        for column in disc_columns
    }

    def encode(frame):
        x_cont = frame[cont_columns].to_numpy(dtype=np.float32)
        x_disc = np.zeros((len(frame), len(disc_columns)), dtype=np.int64)
        for j, column in enumerate(disc_columns):
            x_disc[:, j] = frame[column].astype(str).map(categories[column]).to_numpy(dtype=np.int64)
        return x_cont, x_disc

    raw = {split: encode(frame) for split, frame in frames.items()}
    observed = ~masks["train"][:, cont_idx]
    train_cont = raw["train"][0]
    mean = np.array([train_cont[observed[:, j], j].mean() for j in range(len(cont_idx))], dtype=np.float32)
    scale = np.array([2.0 * train_cont[observed[:, j], j].std() for j in range(len(cont_idx))], dtype=np.float32)
    scale[scale < 1e-8] = 1.0

    meta = TabularMeta(
        name=data.name,
        cont_columns=cont_columns,
        disc_columns=disc_columns,
        vocab_sizes=[len(categories[column]) for column in disc_columns],
        mean=mean,
        scale=scale,
    )
    datasets = [
        ImputationDataset(
            x_cont=(raw[split][0] - mean) / scale,
            x_disc=raw[split][1],
            miss_cont=masks[split][:, cont_idx],
            miss_disc=masks[split][:, disc_idx],
        )
        for split in ("train", "test")
    ]
    log.info(
        "%s | mask=%s rate=%s split=%s | missing: train %.3f, test %.3f",
        data.name, data.mask, data.ratio, data.split,
        masks["train"][:, cont_idx + disc_idx].mean(), masks["test"][:, cont_idx + disc_idx].mean(),
    )
    return {"train": datasets[0], "test": datasets[1]}, meta
