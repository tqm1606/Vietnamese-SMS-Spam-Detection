# Vietnamese SMS Spam Detection

Vietnamese SMS spam classification with PyTorch and the Hugging Face checkpoint `khanhthuan1995/autotrain-sms-spam-vietnamese-51799122495`.

## Dataset and preprocessing

The supplied `vi_dataset.csv` contains 5,819 original rows with columns `labels` and `texts_vi`. After Unicode NFC normalization, whitespace cleanup, removing empty messages, conflicting labels (64 distinct texts), and case-insensitive duplicates, 4,484 messages remain.

| Split | Ham | Spam | Total |
|---|---:|---:|---:|
| Train | 2,648 | 490 | 3,138 |
| Validation | 568 | 105 | 673 |
| Test | 568 | 105 | 673 |
| Total | 3,784 | 700 | 4,484 |

Vietnamese word segmentation uses Underthesea before the checkpoint tokenizer (maximum length 128, padding and truncation). Dataset source (provided by the project author): [Vietnamese SMS Spam Detection Dataset on Kaggle](https://www.kaggle.com/datasets/trnminhmn/vietnamese-sms-spam-detection-dataset). The CSV is not redistributed in this repository. The [checkpoint model card](https://huggingface.co/khanhthuan1995/autotrain-sms-spam-vietnamese-51799122495) documents the separate pretrained model.

## Training workflow

- Baseline: load the existing SMS classification checkpoint and evaluate without training.
- Fine-tuning 1: freeze the encoder, train the classification head with ordinary cross-entropy and AdamW for two epochs.
- Fine-tuning 2: resume from the best FT1 head, unfreeze the encoder, and train the entire model using class-weighted cross-entropy, AdamW, linear warmup and decay, gradient accumulation, FP16 mixed precision, gradient checkpointing, gradient clipping and early stopping.
- Both fine-tuning stages selected epoch 1 by validation Spam F1 (88.12% and 89.90%, respectively).

| Hyperparameter | FT1 | FT2 |
|---|---:|---:|
| Epochs (maximum) | 2 | 3 |
| Learning rate | 1e-4 | 2e-5 |
| Batch size | 4 | 4 |
| Gradient accumulation | 1 | 4 |
| Weight decay (AdamW) | 0.01 (default) | 0.01 |
| Warmup | None | 10% |
| Gradient clipping | None | 1.0 |
| Early stopping patience | None | 2 |

## Limitations

The checkpoint was already trained for SMS classification; overlap between its original training data and this test split has not been ruled out. The supplied source label mapping assumes `1` means Spam and needs confirmation from the original dataset provider. Because the dataset is imbalanced, Spam F1 is more informative than accuracy alone.

## Results

All models were evaluated on the same stratified hold-out test split of 673 messages (568 Ham, 105 Spam), using seed 42. The best epoch was selected by validation Spam F1 before the test evaluation.

| Stage | Accuracy | Spam precision | Spam recall | Spam F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Baseline checkpoint | 84.40% | 50.00% | 0.95% | 1.87% | 46.70% |
| Head-only fine-tuning | 95.69% | 88.78% | 82.86% | 85.71% | 91.59% |
| Full-model fine-tuning | **96.88%** | **94.68%** | **84.76%** | **89.45%** | **93.81%** |

Final confusion matrix (rows: actual Ham/Spam; columns: predicted Ham/Spam):

```text
[[563,  5],
 [ 16, 89]]
```

See `results.csv` for the complete table. The notebook includes saved outputs from the supplied executed notebook (training history, evaluation tables, confusion matrices and prediction demo). The local user path in a warning was removed, the saved plot was re-encoded, and display tables were formatted from their original recorded values for public viewing. No training was rerun.

## Run

```bash
python -m pip install -r requirements.txt
python -m notebook "Vietnamese SMS Spam Detect.ipynb"
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/trnminhmn/vietnamese-sms-spam-detection-dataset) and place `vi_dataset.csv` beside the notebook before running. The CSV is not included in this repository. The notebook performs cleaning and a stratified 70/15/15 split.

## Tóm tắt

Mô hình tốt nhất đạt **96,88% Accuracy** và **89,45% F1 lớp Spam** trên tập test giữ riêng gồm 673 tin nhắn. Quy trình lựa chọn mô hình sử dụng validation Spam F1 và chỉ đánh giá test sau khi chọn epoch.
