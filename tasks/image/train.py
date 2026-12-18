"""Train and evaluate CAHMD on image imputation.

    python -m tasks.image.train data.name=cifar10 data.mask=block
"""

import hydra

from src.trainer import Task, run
from tasks.image.data import build_datasets
from tasks.image.metrics import perceptual_metrics, save_grid
from tasks.image.model import ImageTransformer


def build_model(cfg, schedules, meta):
    return ImageTransformer(
        schedules,
        image_shape=meta.image_shape,
        partition=cfg.train.partition,
        max_block=cfg.train.max_block,
        **cfg.model,
    )


def evaluate(cfg, meta, dataset, x_cont, x_disc, split, tag, final, device, out_dir):
    """FID / LPIPS of the completed images and a figure of the first few."""
    metrics = {}
    if final or cfg.eval.perceptual_every_round:
        metrics = perceptual_metrics(
            x_cont, dataset.x_cont, meta.image_shape, device,
            fid=cfg.eval.fid, lpips=cfg.eval.lpips, max_samples=cfg.eval.max_samples, batch_size=cfg.eval.batch_size,
        )
    if cfg.eval.num_figures > 0:
        save_grid(out_dir / "images" / f"{tag}.png", dataset.x_cont, x_cont, dataset.miss_cont, meta.image_shape, cfg.eval.num_figures)
    return metrics


@hydra.main(config_path="../../configs", config_name="image", version_base=None)
def main(cfg):
    # Errors are reported for pixel values in [0, 1]; the model works in [-1, 1].
    run(cfg, Task(build_datasets, build_model, cont_scale=0.5, evaluate=evaluate))


if __name__ == "__main__":
    main()
