"""Train and evaluate BERT-Tiny with all email text and extracted schedule features."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from transformers import BertModel, BertPreTrainedModel, BertTokenizerFast

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from AI.find_date import find_all_dates
from AI.find_time import find_all_times
from AI.train_classifier import DATA, email_features, fields, fit, linked_groups, predict, split_folds
from AI.transformer.evaluate_bert_tiny import counts, matched

HERE = Path(__file__).resolve().parent
FEATURES = [f"schedule:{name}-count={n}" for name in ("date", "time") for n in range(4)] + [
    "schedule:date-and-time", "schedule:relative-date", "schedule:absolute-date",
    "schedule:ambiguous-time", "schedule:unambiguous-time", "schedule:time-zone",
]


@dataclass
class EmailInput:
    chunks: list
    schedule: list


def mark_mentions(text, sent_date):
    date_spans, time_spans = [], []
    find_all_dates(text, sent_date, spans=date_spans)
    find_all_times(text, spans=time_spans)
    # Insert boundaries by offset so repeated words and overlapping mentions
    # retain their original characters and surrounding context.
    boundaries = defaultdict(list)
    for kind, spans in (("date", date_spans), ("time", time_spans)):
        for start, end in spans:
            boundaries[start].append((1, f" [{kind}: "))
            boundaries[end].append((0, "] "))
    parts = []
    previous = 0
    for index in sorted(boundaries):
        parts.append(text[previous:index])
        parts.extend(marker for _, marker in sorted(boundaries[index]))
        previous = index
    parts.append(text[previous:])
    return "".join(parts)


def encode(email, tokenizer, max_positions):
    # Keep field boundaries while allowing any field to span multiple windows.
    tokens = []
    for field in ("Subject", "Body", "poster_text"):
        if tokens:
            tokens.append(tokenizer.sep_token_id)
        text = email[field]
        if tokenizer.init_kwargs.get("mark_schedule_mentions", False):
            if field == "poster_text":
                posters = [" ".join(p.splitlines()) for p in text.split("\n\n") if p.strip()]
                text = "\n\n".join(mark_mentions(p, email["Date"]) for p in posters)
            else:
                text = mark_mentions(text, email["Date"])
            label = {"Subject": "subject", "Body": "body", "poster_text": "poster"}[field]
            text = f"[{label}] {text}"
        tokens.extend(tokenizer.encode(text, add_special_tokens=False,
                                       truncation=False, verbose=False))
    capacity = max_positions - 2
    pieces = [tokens[start:start + capacity] for start in range(0, len(tokens), capacity)] or [[]]
    if [token for piece in pieces for token in piece] != tokens:
        raise ValueError("Incomplete email token coverage")
    chunks = [[tokenizer.cls_token_id, *piece, tokenizer.sep_token_id] for piece in pieces]
    terms = email_features(email)
    return EmailInput(chunks, [float(name in terms) for name in FEATURES])


class FullTextBert(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size + len(FEATURES), 2)
        self.post_init()

    def forward(self, emails):
        chunks = [torch.tensor(chunk) for email in emails for chunk in email.chunks]
        tokens = nn.utils.rnn.pad_sequence(chunks, batch_first=True,
                                           padding_value=self.config.pad_token_id).to(self.device)
        mask = nn.utils.rnn.pad_sequence([torch.ones_like(chunk) for chunk in chunks],
                                         batch_first=True).to(self.device)
        vectors = self.bert(input_ids=tokens, attention_mask=mask).pooler_output
        groups = vectors.split([len(email.chunks) for email in emails])
        pooled = torch.stack([group.mean(dim=0) for group in groups])
        schedule = pooled.new_tensor([email.schedule for email in emails])
        return self.classifier(torch.cat((self.dropout(pooled), schedule), dim=1))


def train_model(checkpoint, examples, y, train, device):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = FullTextBert.from_pretrained(checkpoint).to(device)
    optimizer = torch.optim.AdamW([
        {"params": model.bert.parameters(), "lr": 5e-5},
        {"params": model.classifier.parameters(), "lr": 1e-3},
    ])
    weights = len(train) / (2 * np.bincount(y[train]))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    targets = torch.tensor(y, device=device)
    model.train()
    for epoch in range(4):
        order = rng.permutation(train)
        for start in range(0, len(order), 32):
            ids = order[start:start + 32].tolist()
            optimizer.zero_grad()
            logits = model([examples[i] for i in ids])
            loss_fn(logits, targets[ids]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"  epoch {epoch + 1} complete", flush=True)
    return model.eval()


@torch.inference_mode()
def score(model, examples):
    scores = []
    for start in range(0, len(examples), 32):
        logits = model(examples[start:start + 32])
        scores.extend((logits[:, 1] - logits[:, 0]).cpu().tolist())
    return np.asarray(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mark-mentions", action="store_true", help="Mark fields and date/time spans in context")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output is None:
        args.output = HERE / ("bert_tiny_marked" if args.mark_mentions else "bert_tiny_full_text")
    torch.set_num_threads(4)
    original = json.loads((DATA / "emails.json").read_text())
    cleaned = {e["email_id"]: e for e in json.loads((HERE / "emails_cleaned.json").read_text())}
    labels = {e["email_id"]: e["is_event"] for e in json.loads((DATA / "events.json").read_text())}
    ids = [e["email_id"] for e in original]
    assert len(set(ids)) == len(ids) and set(ids) == cleaned.keys() == labels.keys()
    y = np.array([int(labels[i]) for i in ids])
    tokenizer = BertTokenizerFast.from_pretrained(args.checkpoint)
    tokenizer.init_kwargs["mark_schedule_mentions"] = args.mark_mentions
    config = FullTextBert.config_class.from_pretrained(args.checkpoint)
    examples = [encode(cleaned[i], tokenizer, config.max_position_embeddings) for i in ids]
    chunks = [len(e.chunks) for e in examples]
    print(f"{len(ids)} emails; {sum(chunks)} chunks; {sum(n > 1 for n in chunks)} multi-chunk; "
          f"maximum {max(chunks)} chunks; verified full token coverage", flush=True)

    folds = split_folds(linked_groups(original, [fields(e) for e in original]), y)
    rows = [email_features(e) for e in original]
    baseline = np.zeros(len(y), dtype=bool)
    scores = np.full(len(y), np.nan)
    for number, test in enumerate(folds, 1):
        train = sorted(set(range(len(y))).difference(test))
        linear = fit([rows[i] for i in train], y[train])
        baseline[test] = [predict(linear, original[i]) for i in test]
        print(f"Fold {number}", flush=True)
        model = train_model(args.checkpoint, examples, y, train, args.device)
        scores[test] = score(model, [examples[i] for i in test])
        reference = counts(y[test], baseline[test])
        print("Baseline", reference, "matched", matched(y[test], scores[test], reference["tp"]), flush=True)
    assert np.isfinite(scores).all()
    reference = counts(y, baseline)
    print("Pooled baseline", reference, "matched", matched(y, scores, reference["tp"]),
          "default", counts(y, scores >= 0), flush=True)

    print("Training final model on all emails", flush=True)
    model = train_model(args.checkpoint, examples, y, list(range(len(y))), args.device)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    restored = FullTextBert.from_pretrained(args.output).to(args.device).eval()
    saved_tokenizer = BertTokenizerFast.from_pretrained(args.output)
    longest = int(np.argmax(chunks))
    sample = encode(cleaned[ids[longest]], saved_tokenizer, restored.config.max_position_embeddings)
    np.testing.assert_allclose(score(restored, [sample]), score(model, [examples[longest]]), atol=1e-6)
    print(f"Verified saved model: {args.output}", flush=True)


if __name__ == "__main__":
    main()
