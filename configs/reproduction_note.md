# Reproduction Notes

## Tabular

For a fair comparison with DiffPuter, we follow its [data splitting protocol](../tasks/tabular/prepare_data.py), including the slight train/test overlap in California Housing and Gesture.

For Table D.7, we excluded any mask that produced an outlier for any baseline. We then randomly selected five masks per dataset and averaged all methods over the same five masks. Use [`data.split`](tabular.yaml) to select one mask per run.

## Image and image–text

Both tasks default to seed 0, BF16, observed-mask gating, and one sample per input. Keep both `seed` and `data.split` fixed to reuse the same masks.

Training stops at epoch 1,000 of a 2,000-epoch cosine schedule. Set `train.stop_epoch=null` to run the full schedule.

| Task | Table D.2 | Default run |
| :--- | :--- | :--- |
| [Image](image.yaml) | 2,000 epochs, peak LR 0.001 | 1,000 epochs, peak LR 0.001, straight-through clamp |
| [Image–text](image_text.yaml) | 1,000 epochs, peak LR 0.001 | 1,000 epochs, peak LR 0.0005, clamp only during evaluation |

### Image

- **FMNIST MNAR.** With Algorithm 2, hard clamping (`model.train_clamp=hard`) over 10 rounds of 200 epochs gave lower in-sample and out-of-sample FID than the default training setup. We kept the model weights and restarted AdamW and the cosine schedule each round.
- **MNAR sampling.** In our image MNAR reruns, the [fixed-context variant](../src/sampler.py#L103-L117) generally performed better and gave more stable FID across seeds. This variant is commented out in `sampler.py`. It differs from Algorithm 2 in the paper by feeding the original masked image and mask to the denoiser at every step.
