# persian-spam-detector

Persian SMS spam classifier: TF-IDF + logistic regression.

## Data

Dataset: https://github.com/MahdiyarGHD/sms-spam-dataset (file `data.json`).
7612 messages: 5022 spam (label 1), 2590 ham (label 0).
The data is not included in this repo. Download it yourself and put `data.json` next to `train.py`.

## Results

Split: 80/20, stratified, random_state=42 (1523 test messages). Single run, so small differences may be noise.

| Model | Accuracy | Ham recall | Spam recall |
|---|---|---|---|
| TF-IDF + LogReg | 0.936 | 0.87 | 0.97 |
| TF-IDF + LogReg (class_weight=balanced) | 0.931 | 0.93 | 0.93 |
