"""Run grouped five-fold evaluation and fit the deployable model. Requires NumPy and SciPy."""
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

if __package__:
    from .classifier import MODEL, email_features, fields, predict
else:
    from classifier import MODEL, email_features, fields, predict

DATA = Path(__file__).with_name("data")


def linked_groups(emails, documents):
    # Connect matching senders, exact titles and near-identical bodies even across senders.
    parent = list(range(len(emails)))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    inverted = defaultdict(list)
    shingles = []
    for i, (email, (subject, body)) in enumerate(zip(emails, documents)):
        for key in [("sender", email["From"].casefold().strip()), ("title", " ".join(subject))]:
            if key[1]:
                if key in seen:
                    parent[root(i)] = root(seen[key])
                seen[key] = i
        phrases = set(zip(body, body[1:], body[2:]))
        overlaps = Counter(j for term in phrases for j in inverted[term])
        for j, shared in overlaps.items():
            union = len(phrases) + len(shingles[j]) - shared
            if shared >= 5 and shared / union >= 0.65:
                parent[root(i)] = root(j)
        for term in phrases:
            inverted[term].append(i)
        shingles.append(phrases)
    groups = defaultdict(list)
    for i in range(len(parent)):
        groups[root(i)].append(i)
    return groups.values()


def split_folds(groups, labels, k=5):
    folds = [[] for _ in range(k)]
    counts = np.zeros((k, 2))
    targets = np.bincount(labels) / k
    for group in sorted(groups, key=len, reverse=True):
        additions = np.bincount(labels[group], minlength=2)
        # Greedy stratification by both classes while keeping each group intact.
        costs = (((counts + additions) / targets) ** 2 - (counts / targets) ** 2).sum(axis=1)
        fold = int(costs.argmin())
        folds[fold].extend(group)
        counts[fold] += additions
    return folds


def fit(rows, labels):
    frequency = Counter(term for row in rows for term in row)
    terms = sorted(term for term, n in frequency.items() if n >= 2)
    index = {term: i for i, term in enumerate(terms)}
    indices = []
    offsets = [0]
    for row in rows:
        indices.extend(sorted(index[t] for t in row if t in index))
        offsets.append(len(indices))
    x = csr_matrix((np.ones(len(indices)), indices, offsets), shape=(len(rows), len(terms)))
    count = np.bincount(labels)
    pos = np.asarray(x[labels == 1].sum(axis=0)).ravel()
    neg = np.asarray(x[labels == 0].sum(axis=0)).ravel()
    ratio = np.log((pos + 1) / (count[1] + 2)) - np.log((neg + 1) / (count[0] + 2))
    scaled = x.multiply(ratio).tocsr()
    balance = len(rows) / (2 * count[labels])

    def loss(parameters):
        w, intercept = parameters[:-1], parameters[-1]
        scores = scaled @ w + intercept
        residual = balance * (expit(scores) - labels)
        value = balance @ (np.logaddexp(0, scores) - labels * scores) + 0.5 * (w @ w)
        return value, np.r_[scaled.T @ residual + w, residual.sum()]

    solution = minimize(loss, np.zeros(len(terms) + 1), jac=True, method="L-BFGS-B",
                        options={"maxiter": 400, "ftol": 1e-8})
    if not solution.success:
        raise RuntimeError(solution.message)
    weights = np.round(solution.x[:-1] * ratio, 7)
    return {"uses_extracted_dates_times": True, "intercept": float(solution.x[-1]),
            "weights": {t: float(w) for t, w in zip(terms, weights) if w}}


def main():
    started = time.perf_counter()
    emails = json.loads((DATA / "emails.json").read_text())
    records = json.loads((DATA / "events.json").read_text())
    labels_by_id = {r["email_id"]: r["is_event"] for r in records}
    email_ids = {e["email_id"] for e in emails}
    if (len(email_ids) != len(emails) or len(labels_by_id) != len(records)
            or email_ids != labels_by_id.keys() or any(type(x) is not bool for x in labels_by_id.values())):
        raise ValueError("Expected one boolean label per unique email ID")
    y = np.array([int(labels_by_id[e["email_id"]]) for e in emails])
    docs = [fields(e) for e in emails]
    rows = [email_features(e) for e in emails]
    groups = linked_groups(emails, docs)
    folds = split_folds(groups, y)
    guesses = np.empty_like(y)
    held_out_fold = np.empty_like(y)
    assert sorted(i for fold in folds for i in fold) == list(range(len(emails)))
    for number, fold in enumerate(folds, start=1):
        train = sorted(set(range(len(y))).difference(fold))
        model = fit([rows[i] for i in train], y[train])
        guesses[fold] = [predict(model, emails[i]) for i in fold]
        held_out_fold[fold] = number
        print("Fold size, accuracy", len(fold), round(np.mean(guesses[fold] == y[fold]), 3))
    print("Groups", len(groups))
    print("Rows = actual [non-event, event], columns = predicted")
    print(np.bincount(2 * y + guesses, minlength=4).reshape(2, 2))
    for actual in (0, 1):
        errors = np.flatnonzero((y == actual) & (guesses != actual))
        print("Sample error IDs for class", actual, [emails[i]["email_id"] for i in errors[:8]])
    start_fit = time.perf_counter()
    model = fit(rows, y)
    print("Full-data fit seconds", round(time.perf_counter() - start_fit, 3))
    MODEL.write_text(json.dumps(model, separators=(",", ":")) + "\n")
    false_positives = []
    for i in np.flatnonzero((y == 0) & (guesses == 1)):
        row = {key: emails[i][key] for key in ("email_id", "Subject", "From", "Date", "Body")}
        false_positives.append(dict(row, labeled_is_event=False, predicted_is_event=True,
                                    held_out_fold=int(held_out_fold[i])))
    (DATA / "false_positives.json").write_text(json.dumps(false_positives, ensure_ascii=False,
                                                        indent=2) + "\n")
    print("Model bytes", MODEL.stat().st_size, "Total seconds", round(time.perf_counter() - started, 2))


if __name__ == "__main__":
    main()
