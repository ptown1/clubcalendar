"""Compare a local Google BERT-Tiny checkpoint on the classifier's grouped folds."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast

if not __package__:
    # Direct script execution needs the project root to resolve the AI package.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from AI.train_classifier import DATA, email_features, fields, fit, linked_groups, predict, split_folds


def finetune(checkpoint, encoded, labels, train, test, device):
    torch.manual_seed(42)
    model = BertForSequenceClassification.from_pretrained(checkpoint, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
    class_counts = np.bincount(labels[train])
    weights = torch.tensor(len(train) / (2 * class_counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    targets = torch.tensor(labels, device=device)
    rng = np.random.default_rng(42)

    def inputs(ids):
        length = int(encoded["attention_mask"][ids].sum(1).max())
        return {key: value[ids, :length].to(device) for key, value in encoded.items()}

    model.train()
    for epoch in range(4):
        order = rng.permutation(train)
        for start in range(0, len(order), 32):
            ids = order[start:start + 32].tolist()
            optimizer.zero_grad()
            logits = model(**inputs(ids)).logits
            loss_fn(logits, targets[ids]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"  epoch {epoch + 1} complete", flush=True)

    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(test), 32):
            logits = model(**inputs(test[start:start + 32])).logits
            scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
    return scores


def counts(y, predictions):
    return {"tp": int(predictions[y == 1].sum()), "fp": int(predictions[y == 0].sum())}


def matched(y, scores, target):
    if target == 0:
        return {"tp": 0, "fp": 0}
    threshold = np.sort(scores[y == 1])[-target]
    return counts(y, scores >= threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    emails = json.loads((DATA / "emails.json").read_text())
    labels = {r["email_id"]: r["is_event"] for r in json.loads((DATA / "events.json").read_text())}
    y = np.array([int(labels[e["email_id"]]) for e in emails])
    folds = split_folds(linked_groups(emails, [fields(e) for e in emails]), y)
    rows = [email_features(e) for e in emails]
    tokenizer = BertTokenizerFast.from_pretrained(args.checkpoint)
    bodies = [re.split(r"this email was (?:instantly )?sent to all college listservs",
                       e["Body"], maxsplit=1, flags=re.I)[0] for e in emails]
    encoded = tokenizer([e["Subject"] for e in emails], bodies, padding="max_length",
                        truncation=True, max_length=192, return_tensors="pt")
    baseline = np.zeros(len(y), dtype=bool)
    scores = np.full(len(y), np.nan)
    for number, test in enumerate(folds, 1):
        train = sorted(set(range(len(y))).difference(test))
        linear = fit([rows[i] for i in train], y[train])
        baseline[test] = [predict(linear, emails[i]) for i in test]
        print(f"Fold {number}, baseline {counts(y[test], baseline[test])}", flush=True)
        scores[test] = finetune(args.checkpoint, encoded, y, train, test, args.device)
        print("Fold recall matched", matched(y[test], scores[test], int(baseline[test][y[test] == 1].sum())), flush=True)
    assert np.isfinite(scores).all()
    reference = counts(y, baseline)
    print("Baseline", reference)
    print("Pooled recall matched", matched(y, scores, reference["tp"]))
    print("BERT default threshold", counts(y, scores >= 0))


if __name__ == "__main__":
    main()
