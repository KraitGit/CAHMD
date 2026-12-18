"""Train and evaluate CAHMD on joint image-report imputation (IU X-Ray).

    torchrun --nproc_per_node=4 -m tasks.image_text.train
    torchrun --nproc_per_node=4 -m tasks.image_text.train data.text_mask=whole_word train.partition_text=group
"""

from functools import lru_cache
from pathlib import Path

import hydra
import pandas as pd

from src.trainer import Task, run
from tasks.image.metrics import perceptual_metrics, save_grid
from tasks.image_text.chexbert import chexbert_f1, decode_reports, load_labeler
from tasks.image_text.data import build_datasets
from tasks.image_text.model import ImageTextTransformer


def build_model(cfg, schedules, meta):
    return ImageTextTransformer(
        schedules,
        image_shape=meta.image_shape,
        text=meta.text,
        partition_image=cfg.train.partition_image,
        partition_text=cfg.train.partition_text,
        max_block=cfg.train.max_block,
        **cfg.model,
    )


@lru_cache(maxsize=None)
def _tokenizer(name):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, use_fast=True)


@lru_cache(maxsize=None)
def _labeler(checkpoint, device):
    return load_labeler(checkpoint, device)


def evaluate(cfg, meta, dataset, x_cont, x_disc, split, tag, final, device, out_dir):
    """Image fidelity (FID / LPIPS) and clinical agreement of the reports (CheX-F1)."""
    metrics = perceptual_metrics(
        x_cont, dataset.x_cont, meta.image_shape, device,
        fid=cfg.eval.fid, lpips=cfg.eval.lpips, max_samples=cfg.eval.max_samples, batch_size=cfg.eval.batch_size,
    )
    tokenizer = _tokenizer(meta.text.model_name)
    true_findings, true_impressions = decode_reports(dataset.x_disc, tokenizer, meta.text)
    findings, impressions = decode_reports(x_disc, tokenizer, meta.text)
    if cfg.eval.chexbert_checkpoint and Path(cfg.eval.chexbert_checkpoint).exists():
        labeler = _labeler(str(cfg.eval.chexbert_checkpoint), str(device))
        metrics.update(chexbert_f1(labeler, true_impressions, impressions, device))

    if cfg.eval.num_figures > 0:
        save_grid(out_dir / "images" / f"{tag}.png", dataset.x_cont, x_cont, dataset.miss_cont, meta.image_shape, cfg.eval.num_figures)
    if final:
        reports = pd.DataFrame(
            {"findings": true_findings, "impression": true_impressions, "imputed_findings": findings, "imputed_impression": impressions}
        )
        reports.to_csv(out_dir / f"reports_{split}.csv", index=False)
    return metrics


@hydra.main(config_path="../../configs", config_name="image_text", version_base=None)
def main(cfg):
    # Errors are reported for pixel values in [0, 1]; the model works in [-1, 1].
    run(cfg, Task(build_datasets, build_model, cont_scale=0.5, evaluate=evaluate))


if __name__ == "__main__":
    main()
