# Credit Card Fraud Detection with GANs (AnoGAN & BiGAN)

Unsupervised fraud detection on the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) using two GAN-based anomaly detection models, **AnoGAN** and **BiGAN**, implemented from scratch in TensorFlow/Keras.

Both models learn only from **normal** transactions. At test time, a transaction the GAN can't reconstruct well gets a high anomaly score and is flagged as fraud. No fraud labels are used during training.

## Results

Test set: 20,000 transactions (all 492 frauds + 19,508 normal), seed 2026.

| Metric | AnoGAN | BiGAN |
|---|---|---|
| ROC-AUC | 0.9383 | **0.9466** |
| Avg Precision (AUPRC) | 0.5716 | **0.5959** |
| Recall | 0.8455 | **0.8821** |
| Precision | **0.2978** | 0.2977 |
| F1 Score | 0.4404 | **0.4451** |
| Accuracy | **0.9472** | 0.9459 |

**Takeaways**
- Both models separate fraud from normal transactions well (ROC-AUC ≈ 0.94–0.95), even though fraud is only 0.17% of the data.
- BiGAN is slightly better on recall, AUC and AUPRC. It is also much faster at inference: one forward pass instead of 200 gradient steps per sample.
- Precision is about 0.30, so roughly 3 in 10 flagged transactions are real fraud. That is typical for unsupervised detectors on data this imbalanced.

## How it works

### AnoGAN ([Schlegl et al., 2017](https://arxiv.org/abs/1703.05921))
1. Train a standard GAN (generator `G`, discriminator `D`) on normal transactions only.
2. For each test sample `x`, search the latent space for the `z` whose `G(z)` is closest to `x` (200 Adam steps, batched on GPU).
3. Anomaly score = `(1-λ)·‖x − G(z)‖² + λ·‖f_D(x) − f_D(G(z))‖²`, where `f_D` is an intermediate discriminator layer.

### BiGAN ([Donahue et al., 2017](https://arxiv.org/abs/1605.09782))
1. Jointly train a generator `G: z → x`, an encoder `E: x → z`, and a discriminator that judges `(x, z)` pairs.
2. After training, `G` and `E` act as approximate inverses.
3. Anomaly score (single forward pass) = reconstruction error of `G(E(x))` + discriminator feature-matching error + `(1 − D(x, E(x)))`.

### Pipeline
- **Preprocessing:** clip `Amount` at the 99th percentile; standard-scale `Time` and `Amount` (V1–V28 are already PCA components).
- **Split:** train on 90% of normal transactions; test on all frauds + a subsample of held-out normals.
- **Training tricks:** label smoothing (0.85 / 0.15), lower discriminator learning rate (5e-5 vs 2e-4), gradient clipping, Adam with β1 = 0.5.
- **Threshold:** Youden's J statistic (maximises TPR − FPR) on the ROC curve.

## Repository structure

```
.
├── notebooks/
│   └── fraud_detection_anogan_bigan.ipynb   # EDA → AnoGAN → BiGAN → comparison
├── requirements.txt
└── README.md
```

## Running it

**Google Colab (easiest):** open the notebook in Colab, set the runtime to GPU (T4), and run all cells. The dataset downloads automatically.

**Locally:**
```bash
git clone https://github.com/<your-username>/credit-card-fraud-anogan-bigan.git
cd credit-card-fraud-anogan-bigan
pip install -r requirements.txt
jupyter notebook notebooks/fraud_detection_anogan_bigan.ipynb
```

The notebook downloads `creditcard.csv` (~150 MB) with `gdown`. You can also get it from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it next to the notebook. A GPU is strongly recommended, because AnoGAN's latent-space search is the slowest step.

## Limitations & future work
- The threshold is tuned on the test set, so threshold-dependent metrics (precision, recall, F1, accuracy) are somewhat optimistic. ROC-AUC and AUPRC don't depend on the threshold. A separate calibration split would fix this.
- Results come from a single seed. Averaging several seeds would make the comparison more reliable.
- Next steps: compare against simpler baselines (Autoencoder, Isolation Forest) and try a WGAN-GP objective.

## Team
Built as a course assignment by **Team 57**: Khwaja Abdul Samad, Abdulla Ovais, Sajid Ali.
