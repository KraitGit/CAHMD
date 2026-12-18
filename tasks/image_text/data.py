"""IU X-Ray image-report pairs prepared by `tasks.image_text.prepare_data`."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data import ImputationDataset
from tasks.image.data import make_image_mask

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


@dataclass
class TextSpec:
    model_name: str
    vocab_size: int
    max_length: int
    mask_token_id: int
    pad_token_id: int
    cls_token_id: int
    sep_token_id: int


@dataclass
class ImageTextMeta:
    image_shape: tuple  # (views, H, W)
    text: TextSpec


def make_text_mask(kind, tokens, maskable, ratio, seed, word_ids=None):
    """Missingness mask (True = missing) over the maskable tokens of each report.

    mcar       - round(ratio * n) tokens chosen uniformly without replacement
    whole_word - whole words (all their word pieces) chosen at random until the
                 number of masked tokens is closest to ratio * n
    """
    rng = np.random.default_rng(seed)
    mask = np.zeros(tokens.shape, dtype=bool)
    for i in range(len(tokens)):
        positions = np.flatnonzero(maskable[i])
        if positions.size == 0:
            continue
        if kind == "mcar":
            count = min(positions.size, int(round(ratio * positions.size)))
            if count > 0:
                mask[i, rng.choice(positions, size=count, replace=False)] = True
        elif kind == "whole_word":
            words = word_ids[i]
            order = rng.permutation(np.unique(words[maskable[i] & (words >= 0)]))
            sizes = np.array([(words == word).sum() for word in order], dtype=np.int64)
            covered = np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(sizes)])
            n_words = int(np.abs(covered - ratio * positions.size).argmin())
            if ratio > 0.0:
                n_words = max(1, n_words)
            mask[i] = np.isin(words, order[:n_words]) & maskable[i]
        else:
            raise ValueError(f"Unknown text mask: {kind} (use: mcar | whole_word)")
    return mask


def build_datasets(cfg):
    data = cfg.data
    root = Path(data.root)
    if not (root / "meta.json").exists():
        raise FileNotFoundError(f"{root} is not prepared; run: python -m tasks.image_text.prepare_data --out-dir {root}")
    info = json.loads((root / "meta.json").read_text())
    text = TextSpec(
        model_name=info["text_model_name"],
        vocab_size=info["vocab_size"],
        max_length=info["max_length"],
        mask_token_id=info["mask_token_id"],
        pad_token_id=info["pad_token_id"],
        cls_token_id=info["cls_token_id"],
        sep_token_id=info["sep_token_id"],
    )
    image_shape = (info["image_channels"], info["image_size"], info["image_size"])
    special = [text.pad_token_id, text.cls_token_id, text.sep_token_id]
    seed = int(cfg.seed) + 1000 * int(data.split)
    # Mask seeds: images train/test/val = seed + 1/2/5, text = seed + 3/4/6.
    offsets = {"train": (1, 3), "test": (2, 4), "val": (5, 6)}

    splits = {}
    for split in SPLITS:
        images = np.load(root / f"{split}_images.npy")
        tokens = np.load(root / f"{split}_tokens.npy")
        word_ids = np.load(root / f"{split}_word_ids.npy").astype(np.int64)
        image_seed, text_seed = (seed + offset for offset in offsets[split])
        miss_image = make_image_mask(data.image_mask, images, image_shape, data.image_ratio / 100.0, image_seed)
        miss_text = make_text_mask(
            data.text_mask, tokens, ~np.isin(tokens, special), data.text_ratio / 100.0, text_seed, word_ids
        )
        splits[split] = ImputationDataset(
            x_cont=images,
            x_disc=tokens,
            miss_cont=miss_image,
            miss_disc=miss_text,
            group_ids=word_ids if cfg.train.partition_text == "group" else None,
        )
        log.info(
            "%-5s %4d pairs | missing: image %.3f (%s), text %.3f of report tokens (%s)",
            split, len(tokens), miss_image.mean(), data.image_mask,
            miss_text.sum() / max(1, (~np.isin(tokens, special)).sum()), data.text_mask,
        )
    return splits, ImageTextMeta(image_shape=image_shape, text=text)
