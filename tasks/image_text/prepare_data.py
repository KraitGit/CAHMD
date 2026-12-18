"""Prepare the IU X-Ray (Indiana University chest X-ray) image-report pairs.

Download and unzip the Kaggle dataset `raddar/chest-xrays-indiana-university`
(`indiana_reports.csv`, `indiana_projections.csv` and the PNG images), then run

    python -m tasks.image_text.prepare_data --raw-dir datasets/iu_xray/raw --out-dir datasets/iu_xray

Every study with a frontal and a lateral view and a non-empty report becomes
one pair: the two views resized and stacked as a 2-channel image in [-1, 1],
and "findings [SEP] impression" tokenized to a fixed length. For each split
the script writes `<split>_images.npy`, `<split>_tokens.npy`,
`<split>_word_ids.npy` (word index of every word piece, -1 for special
tokens) and `<split>_reports.csv`, plus `meta.json`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

VIEWS = ("frontal", "lateral")


def find(raw_dir, filename):
    matches = sorted(raw_dir.rglob(filename), key=lambda path: (len(path.parts), str(path)))
    if not matches:
        raise FileNotFoundError(f"{filename} not found under {raw_dir}")
    return matches[0]


def build_pairs(raw_dir):
    """One row per study with both views and some report text."""
    reports = pd.read_csv(find(raw_dir, "indiana_reports.csv"))
    projections = pd.read_csv(find(raw_dir, "indiana_projections.csv"))
    view = projections["projection"].astype(str).str.strip().str.lower()
    projections["view"] = np.where(view.str.startswith("front"), "frontal", np.where(view.str.startswith("lat"), "lateral", view))

    rows = []
    for uid, group in projections.groupby("uid", sort=True):
        files = {name: list(part["filename"].astype(str)) for name, part in group.groupby("view")}
        if all(name in files for name in VIEWS):
            rows.append({"uid": uid, "frontal": files["frontal"][0], "lateral": files["lateral"][0]})
    reports = reports[["uid", "findings", "impression"]].fillna("").astype({"findings": str, "impression": str})
    pairs = pd.DataFrame(rows).merge(reports, on="uid", how="left")
    pairs = pairs[(pairs["findings"].str.len() > 0) | (pairs["impression"].str.len() > 0)]
    return pairs.reset_index(drop=True), find(raw_dir, pairs["frontal"].iloc[0]).parent


def assign_splits(uids, seed, holdout_ratio):
    """Shuffle the studies; the held-out fraction is halved into test and validation."""
    order = np.array(uids, dtype=np.int64)
    np.random.default_rng(seed).shuffle(order)
    n_holdout = int(round(holdout_ratio * len(order)))
    n_test = (n_holdout + 1) // 2
    split = {int(uid): "train" for uid in order[n_holdout:]}
    split.update({int(uid): "test" for uid in order[:n_test]})
    split.update({int(uid): "val" for uid in order[n_test:n_holdout]})
    return split


def load_view(path, size):
    with Image.open(path) as image:
        image = image.convert("L").resize((size, size), Image.BICUBIC)
        return np.asarray(image, dtype=np.float32) / 127.5 - 1.0


def word_ids(tokens, tokenizer, special_ids):
    """Index of the word each word piece belongs to; -1 for special tokens."""
    ids = np.full(len(tokens), -1, dtype=np.int16)
    word = -1
    for index, (token_id, piece) in enumerate(zip(tokens, tokenizer.convert_ids_to_tokens(tokens.tolist()))):
        if int(token_id) in special_ids:
            continue
        if not piece.startswith("##") or word < 0:
            word += 1
        ids[index] = word
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/iu_xray/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/iu_xray"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--text-model", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--holdout-ratio", type=float, default=0.2, help="fraction of studies held out (half test, half validation)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.text_model, use_fast=True)
    special_ids = {tokenizer.pad_token_id, tokenizer.mask_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id}

    pairs, images_dir = build_pairs(args.raw_dir)
    split_of = assign_splits(pairs["uid"].to_numpy(), args.seed, args.holdout_ratio)
    pairs["split"] = pairs["uid"].map(split_of)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    size, length = args.image_size, args.max_length
    for split in ("train", "val", "test"):
        part = pairs[pairs["split"] == split].reset_index(drop=True)
        images = np.lib.format.open_memmap(
            str(args.out_dir / f"{split}_images.npy"), mode="w+", dtype=np.float32, shape=(len(part), len(VIEWS) * size * size)
        )
        tokens = np.zeros((len(part), length), dtype=np.int64)
        words = np.zeros((len(part), length), dtype=np.int16)
        for i, row in part.iterrows():
            images[i] = np.stack([load_view(images_dir / row[view], size) for view in VIEWS]).reshape(-1)
            encoded = tokenizer(text=row["findings"], text_pair=row["impression"], max_length=length, truncation=True, padding="max_length")
            tokens[i] = encoded["input_ids"]
            words[i] = word_ids(tokens[i], tokenizer, special_ids)
        images.flush()
        np.save(args.out_dir / f"{split}_tokens.npy", tokens)
        np.save(args.out_dir / f"{split}_word_ids.npy", words)
        part[["uid", *VIEWS, "findings", "impression"]].to_csv(args.out_dir / f"{split}_reports.csv", index=False)
        print(f"{split}: {len(part)} pairs")

    meta = {
        "image_size": size,
        "image_channels": len(VIEWS),
        "views": list(VIEWS),
        "text_model_name": args.text_model,
        "vocab_size": tokenizer.vocab_size,
        "max_length": length,
        "mask_token_id": tokenizer.mask_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "cls_token_id": tokenizer.cls_token_id,
        "sep_token_id": tokenizer.sep_token_id,
        "seed": args.seed,
        "holdout_ratio": args.holdout_ratio,
    }
    (args.out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
