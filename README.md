# CAHMD

PyTorch implementation of **Continuously-Augmented Hybrid Masked Diffusion (CAHMD)** for missing data imputation.

![Synchronized unmasking and denoising for a landscape and caption alongside two synthetic IU X-Ray views and their report.](assets/cahmd.gif)

## Contents

- A shared masked diffusion model for continuous and categorical data.
- Observed-mask gating and EM-style training on incomplete data.
- Data preparation, conditional sampling, and evaluation for three tasks.

| Task | Datasets | Evaluation |
| :--- | :--- | :--- |
| Tabular | 9 DiffPuter benchmarks | MAE · RMSE · Accuracy |
| Image | Fashion-MNIST · CIFAR-10 · CelebA · Tiny-ImageNet | RMSE · FID · LPIPS |
| Image–text | IU X-Ray | RMSE · FID · LPIPS · Token accuracy · CheX-F1 |

## Repository Layout

```text
.
├── src/                   # diffusion process, loss, sampler, and trainer
├── tasks/                 # data preparation, models, and evaluation
│   ├── tabular/
│   ├── image/
│   └── image_text/
├── configs/               # one YAML file per task
├── requirements.txt
└── outputs/               # run configurations, metrics, and checkpoints
```

## Installation

```bash
conda create -n cahmd python=3.11 -y
conda activate cahmd
pip install -r requirements.txt
```

Use a CUDA build of PyTorch for GPU training. Run the commands below from the repository root.

## Data and Checkpoints

**Tabular.** Prepare all nine datasets and five masks per missingness mechanism.

```bash
python -m tasks.tabular.prepare_data --name all
```

**Image.** Datasets download automatically on first use.

**Image–text.** Extract [IU X-Ray](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) into `datasets/iu_xray/raw/`, then prepare the paired images and reports.

```bash
python -m tasks.image_text.prepare_data
```

[Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT) downloads automatically. For CheX-F1, place the [CheXbert](https://github.com/stanfordmlgroup/CheXbert) weights at `checkpoints/chexbert.pth`.

## Training and Evaluation

CAHMD evaluates imputation after each training round. The examples below show the same tasks on one GPU and on four GPUs with DistributedDataParallel (DDP).
To evaluate a saved checkpoint, repeat the training command with `eval_only=true`.

### Single GPU

```bash
# Tabular · Adult, 30% MNAR
python -m tasks.tabular.train data.name=adult data.mask=MNAR_logistic_T2 train.method=em

# Image · CIFAR-10, 30% block missingness
python -m tasks.image.train data.name=cifar10 data.mask=block train.partition=block

# Image–text · IU X-Ray, token-level masking
python -m tasks.image_text.train
```

### Multi-GPU (DDP)

Set `--nproc_per_node` to the number of GPUs on the node. The training batch size (`data.batch_size`) is split across GPUs.

```bash
# Tabular · Adult, 30% MNAR
torchrun --standalone --nproc_per_node=4 -m tasks.tabular.train data.name=adult data.mask=MNAR_logistic_T2 train.method=em

# Image · CIFAR-10, 30% block missingness
torchrun --standalone --nproc_per_node=4 -m tasks.image.train data.name=cifar10 data.mask=block train.partition=block

# Image–text · IU X-Ray, token-level masking
torchrun --standalone --nproc_per_node=4 -m tasks.image_text.train
```

## Configuration

| Location | Purpose |
| :--- | :--- |
| [`configs/<task>.yaml`](configs/) | Data, training, sampling, and evaluation settings |
| `outputs/` | Default location for metrics and checkpoints |

Training uses observed-mask gating by default. Set `train.method=em` for EM-style training and use a separate `output_dir` for each variant.

For details on individual options, see the inline comments in the [YAML configuration files](configs/).

## Reproduction Notes

See [configs/reproduction_note.md](configs/reproduction_note.md) for mask selection, training schedules, and differences from the paper.

## Acknowledgments

We thank the authors and maintainers of the following code, pretrained models, and datasets:

- **Tabular:** [DiffPuter](https://github.com/hengruizhang98/DiffPuter) for the data pipeline, [MissingDataOT](https://github.com/BorisMuzellec/MissingDataOT) for the missingness mechanisms, the [UCI Machine Learning Repository](https://archive.ics.uci.edu/), and [California Housing](https://github.com/ageron/handson-ml2/tree/master/datasets/housing).
- **Image:** Fashion-MNIST and CIFAR-10 via [TorchVision](https://github.com/pytorch/vision), [CelebA](https://huggingface.co/datasets/flwrlabs/celeba), and [Tiny-ImageNet](https://huggingface.co/datasets/zh-plus/tiny-imagenet).
- **Image–text:** [IU X-Ray](https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university), [Bio_ClinicalBERT](https://huggingface.co/emilyalsentzer/Bio_ClinicalBERT), and [Hugging Face Transformers](https://github.com/huggingface/transformers).
- **Backbone:** [DiT](https://github.com/facebookresearch/DiT) for the Transformer architecture.
- **Evaluation:** [TorchMetrics](https://github.com/Lightning-AI/torchmetrics), [torch-fidelity](https://github.com/toshas/torch-fidelity), [LPIPS](https://github.com/richzhang/PerceptualSimilarity), and [CheXbert](https://github.com/stanfordmlgroup/CheXbert) for clinical report evaluation.

## Citation

```bibtex
@misc{jeon2026cahmd,
  title={Continuously-Augmented Hybrid Masked Diffusion Model for Data Imputation},
  author={Jeon, Kijung and Tao, Molei},
  year={2026}
}
```

## License

CAHMD is released under the [MIT License](LICENSE). Third-party code, datasets, and weights retain their respective licenses.
