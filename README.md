# Chest X-ray classification: DenseNet-121 vs. mask-guided DenseNet-121

Does telling a chest X-ray classifier *where the lungs and heart are* help it find disease?

This project trains two DenseNet-121 models on the NIH ChestX-ray14 dataset (14 thoracic findings, multi-label). They are identical except for their input:

| Model | Input |
|---|---|
| **DenseNet-121 (baseline)** | contrast-enhanced chest X-ray |
| **Mask-guided DenseNet-121** | the same X-ray with everything **outside the PSPNet lung + heart region dimmed** (no network layer is changed) |

Both are compared with classification metrics, a segmentation check, and Grad-CAM explanations. A live demo runs on Hugging Face Spaces.

- **Live demo:** <https://huggingface.co/spaces/Ishika5406/chestxray-maskguided>
- **Full write-up with every figure:** [REPORT.md](REPORT.md)
- **Code:** [`notebooks/densenet121-pspnet-improved.ipynb`](notebooks/densenet121-pspnet-improved.ipynb) (runs end to end on a Kaggle GPU)

> Research project only. Not a medical device and not for clinical use.

---

## Main findings

| | DenseNet-121 | Mask-guided DenseNet-121 |
|---|---|---|
| Macro AUROC (test) | **0.7990** | 0.7956 |
| Macro AUPRC (test) | **0.2641** | 0.2565 |
| Best validation macro AUROC | **0.8312** | 0.8291 |
| Cardiomegaly Grad-CAM: heat inside annotated boxes | 0.192 | **0.214** |
| Grad-CAM pointing-game hit rate | 0.286 | **0.310** |

1. **The mask-guided input did not improve overall classification.** The macro AUROC difference is -0.0033 (bootstrap 95% CI -0.0059 to -0.0011). That is tiny, and it comes from one training run per model, so treat the two models as roughly tied.
2. **It helped a few classes slightly** (Infiltration +0.008, Edema +0.005, Mass +0.005, Pneumothorax +0.004) **and hurt diffuse ones** (Emphysema about -0.025, Fibrosis about -0.022, read from the plot).
3. **Grad-CAM localisation was slightly better** with masks, but both models rarely put their peak inside the annotated lesion box (about 29-31%).
4. **The masks are decent but not perfect.** Heart-box Dice is 0.796 (IoU 0.671), and the mask-derived cardiothoracic ratio separates Cardiomegaly with AUROC 0.810. But only 52% of Effusion boxes and 68% of Pneumothorax boxes lie inside the predicted lung/heart region, so dimming the outside removes useful context for those findings.

---

## Pipeline

```mermaid
flowchart LR
    A["NIH ChestX-ray14 image"] --> B["Percentile clip + CLAHE + resize 224"]
    A --> C["PSPNet masks (lungs, heart) at 512"]
    B --> D["DenseNet-121 baseline"]
    B --> E["Dim outside lungs/heart"]
    C --> E
    E --> F["Mask-guided DenseNet-121"]
    D --> G["Metrics + Grad-CAM"]
    F --> G
```

## Data

- **Source:** NIH Chest X-ray dataset (ChestX-ray14), used through the Kaggle copy: <https://www.kaggle.com/datasets/nih-chest-xrays/data>. Original release by Wang et al. [1] (NIH Clinical Center). License on Kaggle: CC0 public domain.
- **Content:** 112,120 frontal chest X-rays from 30,805 patients, each labelled with any of 14 findings (or "No Finding"), mined from radiology reports.
- **Metadata files used:** `Data_Entry_2017.csv` (labels, patient IDs), `train_val_list.txt`, `test_list.txt` (official split), `BBox_List_2017.csv` (annotated boxes for 8 findings, used for evaluation only).
- **Splits:** the official test list (25,596 images) is untouched. The train/val pool is split **by patient** 85/15 (seed 42): **73,499 train / 13,025 validation / 25,596 test**, with no patient shared between splits.
- **Imbalance:** 58.7% of training images have no finding. Prevalence ranges from about 16% (Infiltration) to about 0.2% (Hernia), and many labels co-occur.

![Class prevalence and label co-occurrence](results/01_label_stats.png)

## What we did and why

| Step | What | Why |
|---|---|---|
| Contrast preprocessing | 1-99 percentile clip, then CLAHE (clip 2.0, 8x8 tiles), resize to 224 | Chest X-rays have low, uneven contrast and bright markers; clipping stops extremes dominating and CLAHE brings out local detail |
| Normalization | Replicate to 3 channels, ImageNet mean/std | The backbone is ImageNet-pretrained and expects that input |
| Lung + heart masks | PSPNet [3] from TorchXRayVision [4] (trained on ChestX-Det [5]) at 512x512, cached once | Gives anatomy without needing mask labels in NIH data |
| Mask-guided input | Dilate the lung/heart region, soften its edge, keep 30% of the image outside it | Feeds anatomy to the model **without changing any layer**; the only difference from baseline is the input |
| Model | torchvision DenseNet-121 [2], ImageNet weights [12], new 14-output head (same for both) | Standard, strong baseline for this dataset |
| Loss | Asymmetric loss (ASL) [7] | Multi-label, highly imbalanced, many co-occurring labels: each label is its own binary problem and easy negatives are down-weighted |
| Training | AdamW (lr 1e-4), AMP, batch 64, up to 8 epochs, LR reduce on plateau, early stopping, light affine augmentation | Same recipe and seed for both models so only the input differs |
| Thresholds | Per-class F1-optimal threshold chosen on validation | Needed for F1, sensitivity and specificity; AUROC/AUPRC need none |
| Explainability | Grad-CAM [6] on the last DenseNet feature map | Check where each model looks |

## Results

**Per-class AUROC and AUPRC**, with the AUROC difference per class:

![Per-class comparison](images/03_per_class_comparison.png)

**Test-set summary** (thresholds tuned on validation):

| Model | AUROC | AUPRC | F1 | Sensitivity | Specificity |
|---|---|---|---|---|---|
| DenseNet-121 | 0.7990 | 0.2641 | 0.3224 | 0.4467 | 0.8794 |
| Mask-guided DenseNet-121 | 0.7956 | 0.2565 | 0.3098 | 0.3891 | 0.8981 |

The sensitivity/specificity gap likely reflects where the validation-tuned thresholds landed. Compare AUROC and AUPRC for model quality. All per-class ROC curves are in the [report](REPORT.md).

**Training curves** (both models peaked at epoch 4, then early-stopped at epoch 7):

![Training curves](images/02_training_curves.png)

**Segmentation** (random test images: input, PSPNet overlay, mask-guided input):

![Segmentation overlays](images/05_segmentation.png)

NIH ships no lung/heart ground-truth masks, so segmentation quality was checked indirectly using the annotated boxes:

| Check | Result |
|---|---|
| Cardiomegaly: heart-mask bounding box vs. annotated box | Dice 0.796, IoU 0.671 |
| Share of annotated box inside predicted lung+heart | Nodule 0.97, Mass 0.92, Infiltration 0.89, Pneumonia 0.89, Atelectasis 0.87, Cardiomegaly 0.83, Pneumothorax 0.68, Effusion 0.52 |
| Cardiothoracic ratio (from masks) to detect Cardiomegaly | AUROC 0.810 |
| Mean lung / heart area (fraction of image) | 0.29 / 0.08 |

**Grad-CAM** (green box = annotated lesion; left model = baseline, right = mask-guided):

![Grad-CAM comparison](images/06_gradcam.png)

Both models focus well on the heart for Cardiomegaly. For small lesions (Atelectasis, Effusion, Mass, Nodule) the heatmaps are coarse and often miss the box. Both models also show occasional hot spots outside the lungs (for example the top-left corner in the mask-guided Atelectasis and Infiltration examples, and the left-edge band in the baseline Mass example). This is a small sample of six images, so it is an observation, not a conclusion.

---

## Live demo (Hugging Face Space)

**<https://huggingface.co/spaces/Ishika5406/chestxray-maskguided>**

A Gradio app that runs both models, the PSPNet segmentation and Grad-CAM on an image you upload. It runs on ZeroGPU (a shared GPU is attached only while an image is being analysed).

![Gradio demo](images/gradio_demo_example2.png)

### How to use it

1. Open the Space and **upload a frontal (PA/AP) chest X-ray** (PNG or JPG).
2. Pick the **Grad-CAM class** from the dropdown. The default, "Top predicted (mask-guided)", explains whichever class the mask-guided model scores highest.
3. Click **Analyze**.
4. Read the results:
   - **CLAHE input**: what the baseline model sees.
   - **PSPNet lung (blue) / heart (red)**: the predicted masks.
   - **Mask-guided input**: what the second model sees.
   - **Two probability panels**: one per model, for all 14 findings.
   - **Two Grad-CAM images**: where each model looked for the selected class.

![Grad-CAM pair from the demo](images/gradio_gradcam_pair.png)

### Things to know when reading the demo

- Probabilities are **not calibrated**. Asymmetric loss pushes most classes into a flat 15-70% range, so a "65%" is not a 65% chance. Judge a class by its rank and by the per-class threshold, not by the raw percentage.
- **Hernia** is very rare (about 0.2% of training images) and can still show up as the top class with a moderate score.
- The first request after the Space wakes up is slow (weights download, GPU start-up). ZeroGPU also has a daily usage quota.
- Upload only images you are allowed to share, and never real patient data to a public Space.

### Running the app yourself

The app needs `baseline.pt` and `maskguided.pt` (produced by the notebook) in the same folder as `app.py`.

```bash
pip install gradio spaces torch torchvision torchxrayvision opencv-python-headless numpy
python app/app.py
```

As written, `app.py` moves the models to CUDA (a requirement of ZeroGPU), so locally you need a CUDA GPU. To run on CPU, change `DEV = "cuda"` to `DEV = "cpu"` near the top of the file.

---

## Reproduce the experiment

1. Create a Kaggle notebook, add the **NIH Chest X-rays** dataset, and turn on a **GPU** and **Internet** (needed for the pretrained weights).
2. Import `notebooks/densenet121-pspnet-improved.ipynb` and run all cells. Set `FRAC = 0.1` in the config cell for a quick dry run.
3. The notebook writes plots, CSV tables and the two weight files to `/kaggle/working/outputs`.

Key settings (config cell): seed 42, image size 224, batch 64, learning rate 1e-4, up to 8 epochs, `BG_KEEP = 0.3`, loss = ASL.

## Repository layout

```
.
├── README.md
├── REPORT.md                 full write-up with all figures
├── notebooks/
│   └── densenet121-pspnet-improved.ipynb
├── app/
│   ├── app.py                Gradio app (ZeroGPU)
│   └── requirements.txt
├── images/                   figures used in README and REPORT
└── results/                  CSV tables exported by the notebook (optional)
```

## Limitations

- **One training run per model** (seed 42). The bootstrap interval only covers test-set sampling, not run-to-run variation, so a 0.003 AUROC gap is within what different seeds could produce.
- NIH labels are text-mined from reports and are known to be noisy [9], especially Infiltration and Pneumonia.
- Absolute performance (macro AUROC about 0.80) is below commonly reported DenseNet-121 numbers on this dataset (CheXNet [10] reports roughly 0.84 on its own split). Splits, resolution and training length differ, so they are not directly comparable, and we did not try to close the gap.
- Segmentation is evaluated with proxies, not ground-truth masks. PSPNet was trained on a different dataset, so mask quality varies between images.
- Why the masks did not help is a hypothesis (lost context, bright mask border), not something these experiments isolate.

## References

1. Huang G, Liu Z, van der Maaten L, Weinberger KQ. *Densely connected convolutional networks.* CVPR 2017.
2. Zhao H, Shi J, Qi X, Wang X, Jia J. *Pyramid scene parsing network.* CVPR 2017.
3. Cohen JP, Viviano JD, Bertin P, et al. *TorchXRayVision: A library of chest X-ray datasets and models.* MIDL 2022 (PMLR 172:231-249).
4. Lian J, Liu J, Zhang S, et al. *A structure-aware relation network for thoracic diseases detection and segmentation.* IEEE Transactions on Medical Imaging, 2021 (ChestX-Det).
5. Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. *Grad-CAM: Visual explanations from deep networks via gradient-based localization.* ICCV 2017.
6. Ridnik T, Ben-Baruch E, Zamir N, Noy A, Friedman I, Protter M, Zelnik-Manor L. *Asymmetric loss for multi-label classification.* ICCV 2021.
7. Zuiderveld K. *Contrast limited adaptive histogram equalization.* In: Graphics Gems IV, Academic Press, 1994, pp. 474-485.
8. Oakden-Rayner L. *Exploring the ChestXray14 dataset: problems.* Blog post, December 2017.

