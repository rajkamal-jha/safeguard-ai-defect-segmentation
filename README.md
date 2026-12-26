# SafeGuard AI: steel surface defect segmentation

**Bigger input or bigger model?** When a segmentation model is not good enough, a
common next step is a larger encoder. On this dataset, that hardly helped. Making
the input twice as large did, with the same encoder.

The task is to find four types of defects in steel images, pixel by pixel. About half
of the images have no defect at all, and the rarest class covers only 0.018% of all
pixels.

Built for the Kaggle competition
[Industrial Surface Defect Detection](https://www.kaggle.com/competitions/industrial-surface-defect-detection).

**Best Kaggle score: 0.7363**, with an ensemble of two models. The final notebook,
which trains three models in one Kaggle session, scored 0.7355.

📄 **[Read the report (4 pages)](report/safeguard_ai_report.pdf)**

![Image, real mask and prediction for one typical example of each defect class](figures/predictions.png)

*Typical examples from the best model, not the best ones: medium-sized defects with a
Dice close to the median of their class.*

## Results

Kaggle public score, one row per experiment. All scores except DeepLabV3+ use
test-time augmentation (4 flips).

| Model | Weights | Input | Kaggle | Notebook |
|---|---|---|---:|---|
| DeepLabV3+ (early run, no augmentation at test time) | scratch | 1× | 0.6085 | [03](notebooks/03_DEEPLab_v3.ipynb) |
| U-Net++ (ResNet-34) | ImageNet | 1× | 0.6705 | [06_1](notebooks/06_1_UNet_pp_finetuned.ipynb) |
| Residual U-Net++ | scratch | 1× | 0.6730 | [04](notebooks/04_UNET_PP-rollback.ipynb) |
| Residual U-Net + attention | scratch | 1× | 0.6750 | [02](notebooks/02_UNET_baseline.ipynb) |
| ConvNeXt-Tiny + FPN | ImageNet | 1× | 0.7082 | [07_1](notebooks/07_1_ConvNExt_FPN.ipynb) |
| SegFormer-B2 | ImageNet | 1× | 0.7124 | [05_2](notebooks/05_2_SegFormer_B2_pretrained_v2.ipynb) |
| SegFormer-B4 | ImageNet | 1× | 0.7167 | [05_5](notebooks/05_5_segformer_b4_1x.ipynb) |
| ConvNeXt-Tiny + FPN (two runs) | ImageNet | 2× | 0.718, 0.723 | [07_2](notebooks/07_2_ConvNExt_FPN.ipynb) |
| SegFormer-B2 | ImageNet | 2× | 0.7320 | [05_3](notebooks/05_3_SegFormer_B2_2x_v2.ipynb) |
| SegFormer-B3 | ImageNet | 2× | 0.7332 | [05_4](notebooks/05_4_SegFormer_B3_pretrained.ipynb) |
| **Ensemble:** SegFormer-B2 2× + ConvNeXt 2× | | | **0.7363** | [07_2](notebooks/07_2_ConvNExt_FPN.ipynb) |

1× is the original size (128 × 800), 2× is 256 × 1600.

## What I learned

- **A bigger input beat a bigger model.** Doubling the input gave SegFormer-B2 +0.020 on
  Kaggle. Larger encoders (B3, B4) gave at most +0.004, which is within the difference
  between two runs of the same model (about 0.005).
- **It is not free.** An epoch takes about 421 s for B2 at 2×, 223 s for B4 at 1× and
  127 s for B2 at 1×.
- **The larger input helps small defects.** The gain is clear for defects of 300 to 3,000
  pixels, and there is no clear gain above that ([09](notebooks/09_visualisation.ipynb)).
- **Matching the metric came first.** My first local metric gave 0.781 for a model that
  scored only 0.705 on Kaggle. After I averaged over classes the way Kaggle does, local
  scores could be trusted.
- **Rare classes are still the weak point.** The best model finds nothing in about 1 of 7
  images with defect a or b. Defect c causes the most false alarms.
- **My rollback scheduler made no difference here.** Over 5 paired seeds, SegFormer
  scored 0.7139 with it and 0.7133 with `ReduceLROnPlateau`
  ([08_1](notebooks/08_1_rollback_ablation_seg_b2.ipynb)). I studied when it does
  help in [rollback-lr-scheduler](https://github.com/rajkamal-jha/rollback-lr-scheduler).

<img src="figures/input_vs_encoder.png" width="480" alt="Validation score of B2 and B4 at 1x, and B2 and B3 at 2x">

*Each dot is one training run. The shaded band is the full range of ten B2 runs at 1×.*

![Dice by defect size, and the gain from the larger input](figures/dice_by_size.png)

## How it works

1. **Data:** decode the RLE masks, split 80/20 by image, and augment with flips, small
   rotations and brightness changes.
2. **Loss:** weighted BCE + Dice + a top-k term that punishes the strongest false
   predictions on images without that defect.
3. **Training:** AdamW with a lower learning rate for the pretrained encoder, mixed
   precision, and a guard that recovers from NaN values.
4. **After training:** average the predictions over 4 flips, then choose a threshold and
   a minimum defect size for each class on the validation set.
5. **Ensemble:** a weighted average with separate weights for each class.

**The score** is 0.7 × Dice + 0.3 × Empty Accuracy, averaged over the four classes. Dice
counts on images that contain the defect. Empty Accuracy is the share of images
without the defect where nothing was predicted, so a single wrong pixel costs
that image.

## What is in this repository

```text
├── notebooks/    one notebook per experiment, numbered in order
├── src/          models, loss, metric, training loop, inference
├── results/      training histories, validation scores and error counts (CSV)
├── figures/      data exploration and results
└── report/       report (PDF)
```

Two good places to start:
- [`09_visualisation`](notebooks/09_visualisation.ipynb): what the trained models get right and wrong
- [`10_final_kaggle_run`](notebooks/10_final_kaggle_run.ipynb): the whole pipeline in one notebook,
  with three models and the ensemble, trained on two T4 GPUs

## Running it

1. `pip install -r requirements.txt`
2. Put the competition data in `dataset/`, which is not included here:

   ```text
   dataset/
   ├── train/                  images
   ├── test/                   images
   ├── train.csv
   └── sample_submission.csv
   ```
3. Run a notebook from inside `notebooks/`. The local runs used a laptop RTX 4060 with
   8 GB of memory.

The final notebook runs on Kaggle and expects the code as a Kaggle dataset.
Trained weights are not included.

## Limits

One dataset and one random validation split, with only 63 images of the rarest
class. Most models were trained once, so differences below about 0.01 should not be read as real.
