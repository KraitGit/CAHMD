"""Download and prepare DiffPuter's nine tabular datasets.

Writes train/test CSVs, category maps, and masks (True = missing).
Adapted from https://github.com/hengruizhang98/DiffPuter (MIT).
"""

import argparse
import json
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import torch
from pandas.api.types import is_numeric_dtype
from scipy import optimize

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "info"

UCI = "https://archive.ics.uci.edu/static/public"
SOURCES = {
    "adult": f"{UCI}/2/adult.zip",
    "default": f"{UCI}/350/default+of+credit+card+clients.zip",
    "magic": f"{UCI}/159/magic+gamma+telescope.zip",
    "shoppers": f"{UCI}/468/online+shoppers+purchasing+intention+dataset.zip",
    "news": f"{UCI}/332/online+news+popularity.zip",
    "gesture": f"{UCI}/302/gesture+phase+segmentation.zip",
    "letter": f"{UCI}/59/letter+recognition.zip",
    "bean": f"{UCI}/602/dry+bean+dataset.zip",
    "california": "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
}
DATASETS = tuple(SOURCES)
MECHANISMS = ("MCAR", "MAR", "MNAR_logistic_T2")
GESTURE_FILES = ("a1_va3", "a2_va3", "a3_va3", "b1_va3", "b1_va3", "c1_va3", "c3_va3")

TRAIN_RATIO = 0.7
SPLIT_SEED = 1234
TORCH_SEED = 1234
MASKS_PER_MECHANISM = 10  # drawn by the official script; fewer can be saved


# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------


def fetch(name, raw_dir):
    """Download the source file of ``name`` into ``raw_dir`` and unpack it."""
    url = SOURCES[name]
    path = raw_dir / url.rsplit("/", 1)[-1]
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        urlretrieve(url, partial)
        partial.rename(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            archive.extractall(raw_dir)


def find(raw_dir, filename):
    """Return the first file called ``filename`` below ``raw_dir``."""
    matches = sorted(raw_dir.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"{filename} not found under {raw_dir}")
    return matches[0]


def load_adult(raw_dir):
    return pd.read_csv(find(raw_dir, "adult.data"), header=None).dropna()


def load_default(raw_dir):
    path = find(raw_dir, "default of credit card clients.xls")
    return pd.read_excel(path, sheet_name="Data", header=1).drop(columns="ID").dropna()


def load_magic(raw_dir):
    return pd.read_csv(find(raw_dir, "magic04.data"), header=None).dropna()


def load_shoppers(raw_dir):
    return pd.read_csv(find(raw_dir, "online_shoppers_intention.csv")).dropna()


def load_news(raw_dir):
    """Drop the URL and merge the one-hot channel and weekday blocks into two codes."""
    frame = pd.read_csv(find(raw_dir, "OnlineNewsPopularity.csv")).drop(columns="url")
    channel, weekday = frame.columns[12:18], frame.columns[30:38]
    out = frame.drop(columns=[*channel, *weekday])
    out["data_channel"] = frame[channel].astype(int).to_numpy().argmax(axis=1)
    out["weekday"] = frame[weekday].astype(int).to_numpy().argmax(axis=1)
    return out


def load_gesture(raw_dir):
    parts = [pd.read_csv(find(raw_dir, f"{stem}.csv")).to_numpy() for stem in GESTURE_FILES]
    return pd.DataFrame(np.concatenate(parts, axis=0))


def load_letter(raw_dir):
    """Move the letter label from the first to the last column."""
    frame = pd.read_csv(find(raw_dir, "letter-recognition.data"), header=None)
    return frame[[*frame.columns[1:], frame.columns[0]]]


def load_bean(raw_dir):
    path = find(raw_dir, "Dry_Bean_Dataset.xlsx")
    return pd.read_excel(path, sheet_name="Dry_Beans_Dataset", header=1).dropna()


def load_california(raw_dir):
    return pd.read_csv(find(raw_dir, "housing.csv"))


LOADERS = {
    "adult": load_adult,
    "default": load_default,
    "magic": load_magic,
    "shoppers": load_shoppers,
    "news": load_news,
    "gesture": load_gesture,
    "letter": load_letter,
    "bean": load_bean,
    "california": load_california,
}


# ---------------------------------------------------------------------------
# Split and category maps
# ---------------------------------------------------------------------------


def load_info(name):
    return json.loads((ASSETS_DIR / f"{name}.json").read_text())


def split_indices(data, info, rng):
    """Shuffle row indices with ``rng`` and split them 70/30 like the official script.

    Without categorical columns, rows with NaN in any column but the last are
    left out of the shuffle. The test size is still ``len(data) - n_train``,
    so the last ``n_test`` shuffled rows can overlap the training rows.
    """
    if info["cat_col_idx"]:
        keep = np.arange(len(data))
    else:
        features = data.to_numpy()[:, :-1].astype(np.float32)
        keep = np.flatnonzero(~np.isnan(features).any(axis=1))
    n_train = int(len(keep) * TRAIN_RATIO)
    n_test = len(data) - n_train
    rng.shuffle(keep)
    return keep[:n_train], keep[-n_test:]


def write_split(data_dir, info):
    data = pd.read_csv(data_dir / "data.csv")
    train_idx, test_idx = split_indices(data, info, np.random.RandomState(SPLIT_SEED))
    if (len(train_idx), len(test_idx)) != (info["train_num"], info["test_num"]):
        raise RuntimeError(
            f"{info['name']}: split has {len(train_idx)}/{len(test_idx)} rows, "
            f"expected {info['train_num']}/{info['test_num']}; the source data may have changed"
        )
    data.loc[train_idx].to_csv(data_dir / "train.csv", index=False)
    data.loc[test_idx].to_csv(data_dir / "test.csv", index=False)


def categorical_target(data, info):
    """Return the target column name if it is non-numeric, else ``None``."""
    if not info["target_col_idx"]:
        return None
    column = data.columns[info["target_col_idx"][0]]
    return None if is_numeric_dtype(data[column]) else column


def write_category_maps(data_dir, info):
    """Index categories in order of first appearance in ``data.csv``."""
    data = pd.read_csv(data_dir / "data.csv")
    columns = {column: data[column].astype(str) for column in data.columns[info["cat_col_idx"]]}
    target = categorical_target(data, info)
    if target is not None:
        columns[target] = data[target]
    for column, values in columns.items():
        mapping = {category: index for index, category in enumerate(values.unique())}
        with open(data_dir / f"{column}_map_idx.json", "w") as f:
            json.dump(mapping, f)


# ---------------------------------------------------------------------------
# Missingness masks
# ---------------------------------------------------------------------------


def encode_columns(frame, columns, data_dir, as_str):
    """Map categorical columns to float32 indices with the saved category maps."""
    codes = []
    for column in columns:
        mapping = json.loads((data_dir / f"{column}_map_idx.json").read_text())
        values = frame[column].astype(str) if as_str else frame[column]
        codes.append(values.map(mapping).to_numpy().astype(np.float32))
    return np.stack(codes, axis=1) if codes else np.zeros((len(frame), 0), np.float32)


def feature_matrix(frame, info, data_dir, target):
    """Build the float32 matrix that the official MAR/MNAR models are fitted on.

    Blocks are stacked as [numerical, categorical codes, target] and then indexed
    with ``num_col_idx + cat_col_idx + target_col_idx``. This applies the index
    permutation instead of its inverse, so for mixed-type datasets column ``j``
    of the matrix is not column ``j`` of the mask. Kept for bit-exact masks.
    """
    cols = frame.columns
    blocks = [
        frame[cols[info["num_col_idx"]]].to_numpy().astype(np.float32),
        encode_columns(frame, cols[info["cat_col_idx"]], data_dir, as_str=True),
    ]
    if target is None:
        blocks.append(frame[cols[info["target_col_idx"]]].to_numpy().astype(np.float32))
    else:
        blocks.append(encode_columns(frame, [target], data_dir, as_str=False))
    order = info["num_col_idx"] + info["cat_col_idx"] + info["target_col_idx"]
    return np.concatenate(blocks, axis=1)[:, order]


def rate_gap(intercept, logits, p):
    return torch.sigmoid(logits + intercept).mean().item() - p


def fit_intercepts(inputs, coeffs, p):
    """Bisect one intercept per column so that its mean missing probability is ``p``."""
    intercepts = torch.zeros(coeffs.shape[1])
    for j in range(coeffs.shape[1]):
        logits = inputs.mv(coeffs[:, j])
        intercepts[j] = optimize.bisect(rate_gap, -500, 500, args=(logits, p))
    return intercepts


def logistic_mask(x, n_inputs, p, rng, generator, mask_inputs):
    """Mask the non-input columns of ``x`` with a random logistic model of the input columns.

    The model weights are normalized so that each logit has unit variance. If
    ``mask_inputs`` is set, the input columns are then masked completely at random
    with rate ``p``.
    """
    n, d = x.shape
    inputs = rng.choice(d, n_inputs, replace=False)
    targets = np.setdiff1d(np.arange(d), inputs)
    coeffs = torch.randn(n_inputs, len(targets), dtype=x.dtype, generator=generator)
    coeffs /= torch.std(x[:, inputs].mm(coeffs), 0, keepdim=True)
    intercepts = fit_intercepts(x[:, inputs], coeffs, p)
    probs = torch.sigmoid(x[:, inputs].mm(coeffs) + intercepts)
    mask = np.zeros((n, d), dtype=bool)
    mask[:, targets] = (torch.rand(n, len(targets), generator=generator) < probs).numpy()
    if mask_inputs:
        mask[:, inputs] = (torch.rand(n, n_inputs, generator=generator) < p).numpy()
    return mask


def draw_mask(mechanism, x, p, rng, generator):
    """Draw one mask; ``rng`` is a numpy RandomState, ``generator`` a torch Generator.

    MAR keeps 30% of the columns fully observed (10% if p > 0.3) and masks the
    others with rate p / (1 - q) through a logistic model of the observed ones.
    MNAR_logistic_T2 uses the same model with rate p, then masks its input
    columns completely at random, so missingness depends on unobserved values.
    """
    if mechanism == "MCAR":
        return rng.random_sample(x.shape) < p
    q = 0.3 if p <= 0.3 else 0.1
    n_inputs = max(int(q * x.shape[1]), 1)
    x = torch.from_numpy(x)
    if mechanism == "MAR":
        return logistic_mask(x, n_inputs, p / (1 - q), rng, generator, mask_inputs=False)
    return logistic_mask(x, n_inputs, p, rng, generator, mask_inputs=True)


def generate_masks(x_train, x_test, p, rng, generator):
    """Yield ``(mechanism, k, train_mask, test_mask)`` in the official drawing order."""
    for mechanism in MECHANISMS:
        for k in range(MASKS_PER_MECHANISM):
            yield (
                mechanism,
                k,
                draw_mask(mechanism, x_train, p, rng, generator),
                draw_mask(mechanism, x_test, p, rng, generator),
            )


def mask_rng(name, data_dir, info):
    """Return the numpy RandomState positioned where the official masks start.

    The official script draws the masks right after its split shuffle, from the
    same global numpy stream. California is never split by that script: its masks
    follow Dry Bean's masks in the same run, so Dry Bean's draws are replayed.
    Only array shapes affect how far a draw advances the stream, so placeholder
    data of Dry Bean's shape is enough.
    """
    if name != "california":
        rng = np.random.RandomState(SPLIT_SEED)
        split_indices(pd.read_csv(data_dir / "data.csv"), info, rng)
        return rng
    bean = load_info("bean")
    rng = np.random.RandomState(SPLIT_SEED)
    rng.shuffle(np.arange(bean["train_num"] + bean["test_num"]))
    width = len(bean["num_col_idx"]) + len(bean["cat_col_idx"]) + len(bean["target_col_idx"])
    placeholder = np.random.default_rng(0).standard_normal
    x_train = placeholder((bean["train_num"], width), dtype=np.float32)
    x_test = placeholder((bean["test_num"], width), dtype=np.float32)
    for _ in generate_masks(x_train, x_test, 0.3, rng, torch.Generator()):
        pass
    return rng


def write_masks(name, data_dir, info, mechanisms, rate, num_splits):
    """Save the first ``num_splits`` masks of each requested mechanism at ``rate`` percent.

    All mechanisms are drawn in the official order, so that the saved masks do
    not depend on which ones are requested. Every rate starts from the same random
    streams, so MCAR masks are nested across rates.
    """
    target = categorical_target(pd.read_csv(data_dir / "data.csv"), info)
    x_train, x_test = (
        feature_matrix(pd.read_csv(data_dir / f"{split}.csv"), info, data_dir, target)
        for split in ("train", "test")
    )
    rng = mask_rng(name, data_dir, info)
    generator = torch.Generator().manual_seed(TORCH_SEED)
    last = max(mechanisms, key=MECHANISMS.index)
    features = info["num_col_idx"] + info["cat_col_idx"]
    observed_rates = {}
    for mechanism, k, train_mask, test_mask in generate_masks(x_train, x_test, rate / 100, rng, generator):
        if mechanism in mechanisms and k < num_splits:
            out_dir = data_dir / "masks" / f"rate{rate}" / mechanism
            out_dir.mkdir(parents=True, exist_ok=True)
            np.save(out_dir / f"train_mask_{k}.npy", train_mask)
            np.save(out_dir / f"test_mask_{k}.npy", test_mask)
            observed_rates.setdefault(mechanism, []).append(
                (train_mask[:, features].mean(), test_mask[:, features].mean())
            )
        if mechanism == last and k == num_splits - 1:
            break
    for mechanism, values in observed_rates.items():
        train, test = 100 * np.mean(values, axis=0)
        print(f"[{name}] rate{rate} {mechanism}: {train:.1f}% (train) / {test:.1f}% (test) of features missing")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def prepare(name, data_root, mechanisms, rates, num_splits):
    info = load_info(name)
    data_dir = data_root / name
    fetch(name, data_dir / "raw")
    LOADERS[name](data_dir / "raw").to_csv(data_dir / "data.csv", index=False)
    write_split(data_dir, info)
    write_category_maps(data_dir, info)
    print(f"[{name}] train {info['train_num']} rows, test {info['test_num']} rows")
    for rate in rates:
        write_masks(name, data_dir, info, mechanisms, rate, num_splits)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--name", nargs="+", default=["all"], choices=[*DATASETS, "all"], metavar="NAME",
        help=f"datasets to prepare, or 'all' (default): {', '.join(DATASETS)}",
    )
    parser.add_argument("--data-root", type=Path, default=Path("datasets/tabular"), help="output directory")
    parser.add_argument(
        "--masks", nargs="+", default=list(MECHANISMS), choices=MECHANISMS, metavar="MECHANISM",
        help=f"missingness mechanisms to save (default: all of {', '.join(MECHANISMS)})",
    )
    parser.add_argument(
        "--rates", nargs="+", type=int, default=[30],
        help="missing rates in percent (default: 30, the DiffPuter benchmark)",
    )
    parser.add_argument(
        "--num-splits", type=int, default=5,
        help=f"mask realizations to save per mechanism (1-{MASKS_PER_MECHANISM})",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.num_splits <= MASKS_PER_MECHANISM:
        parser.error(f"--num-splits must be between 1 and {MASKS_PER_MECHANISM}")
    if not all(0 < rate < 100 for rate in args.rates):
        parser.error("--rates must be between 1 and 99")
    return args


def main(argv=None):
    args = parse_args(argv)
    names = DATASETS if "all" in args.name else dict.fromkeys(args.name)
    for name in names:
        prepare(name, args.data_root, args.masks, args.rates, args.num_splits)


if __name__ == "__main__":
    main()
