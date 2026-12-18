"""Clinical agreement of imputed reports, measured with the CheXbert labeler.

CheXbert (Smit et al., 2020) labels a report impression with 14 chest
conditions. CheX-F1 is the macro F1 over the conditions between the positive
labels of the ground-truth and of the imputed reports. The labeler weights
(`chexbert.pth`) are distributed by the Stanford ML Group.
"""

from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn

CONDITIONS = (
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding",
)
POSITIVE = 1  # class indices: 0 blank, 1 positive, 2 negative, 3 uncertain


class CheXbertLabeler(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import BertConfig, BertModel

        self.bert = BertModel(BertConfig())
        self.dropout = nn.Dropout(0.1)
        self.linear_heads = nn.ModuleList([nn.Linear(768, 4) for _ in range(13)] + [nn.Linear(768, 2)])

    def forward(self, input_ids, attention_mask):
        hidden = self.dropout(self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0])
        return torch.stack([head(hidden).argmax(dim=1) for head in self.linear_heads], dim=1)


def load_labeler(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
    model = CheXbertLabeler()
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    return model.to(device).eval()


def decode_reports(tokens, tokenizer, text):
    """Split each token row "[CLS] findings [SEP] impression [SEP]" into its two texts."""

    def to_text(ids):
        pieces = [piece for piece in tokenizer.convert_ids_to_tokens(ids) if piece not in ("[PAD]", "[CLS]", "[SEP]")]
        return tokenizer.convert_tokens_to_string(pieces).strip()

    findings, impressions = [], []
    for row in tokens.tolist():
        while row and row[-1] == text.pad_token_id:
            row.pop()
        if text.sep_token_id not in row:
            findings.append(to_text(row))
            impressions.append("")
            continue
        first = row.index(text.sep_token_id)
        rest = row[first + 1 :]
        if text.sep_token_id in rest:
            rest = rest[: rest.index(text.sep_token_id)]
        findings.append(to_text(row[1:first] if row[0] == text.cls_token_id else row[:first]))
        impressions.append(to_text(rest))
    return findings, impressions


@lru_cache(maxsize=None)
def _tokenizer():
    from transformers import BertTokenizer

    return BertTokenizer.from_pretrained("bert-base-uncased")


@torch.inference_mode()
def positive_labels(labeler, reports, device, batch_size=18):
    """(N, 14) bool matrix of the conditions CheXbert marks positive."""
    tokenizer = _tokenizer()
    reports = [report.replace("\n", " ").strip() or " " for report in reports]
    labels = []
    for start in range(0, len(reports), batch_size):
        batch = tokenizer(reports[start : start + batch_size], padding=True, truncation=True, max_length=512, return_tensors="pt")
        labels.append(labeler(batch["input_ids"].to(device), batch["attention_mask"].to(device)).cpu())
    return torch.cat(labels).numpy() == POSITIVE


def chexbert_f1(labeler, true_impressions, imputed_impressions, device):
    from sklearn.metrics import f1_score

    truth = positive_labels(labeler, true_impressions, device)
    imputed = positive_labels(labeler, imputed_impressions, device)
    return {
        "chex_f1": float(f1_score(truth, imputed, average="macro", zero_division=0)),
        "chex_f1_micro": float(f1_score(truth, imputed, average="micro", zero_division=0)),
        "chex_label_acc": float(np.mean(truth == imputed)),
    }
