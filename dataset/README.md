# Dataset

This repository does **not** include the training and evaluation datasets due to their large size and licensing restrictions.

## Required Datasets

### 1. MRL Eye Dataset

Used for training the CNN-based eye state classifier.

Expected structure:

```text
dataset/
├── train/
│   ├── awake/
│   └── sleepy/
├── val/
│   ├── awake/
│   └── sleepy/
└── test/
    ├── awake/
    └── sleepy/
```

---

## Dataset Preparation

1. Download the dataset from the official source.
2. Split the images into **training**, **validation**, and **test** sets.
3. Organize the folders as shown above.
4. Update `config.json` if your dataset path differs from the default.

---

## Notes

- The dataset is **not distributed** with this repository.
- Ensure the folder structure matches the expected layout before training or evaluation.
- The trained model can be regenerated using the provided training scripts.