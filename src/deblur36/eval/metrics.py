"""Recognition metrics (experiment-design.md section 7).

Each predicted string is aligned to the truth by Levenshtein alignment. A predicted character is
correct if it is aligned to an identical true character, and wrong if it is a substitution or an
insertion. Deletions have no predicted character and are counted separately as misses.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Alignment:
    correct: int = 0
    substitutions: list[tuple[str, str]] = field(default_factory=list)   # (true, predicted)
    insertions: int = 0
    deletions: int = 0

    @property
    def wrong(self) -> int:
        return len(self.substitutions) + self.insertions

    @property
    def edits(self) -> int:
        return len(self.substitutions) + self.insertions + self.deletions


def align(truth: str, pred: str) -> Alignment:
    """Minimum-edit alignment with unit costs. Ties prefer match/substitution, then deletion."""
    n, m = len(truth), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (truth[i - 1] != pred[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    a, i, j = Alignment(), n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (truth[i - 1] != pred[j - 1]):
            if truth[i - 1] == pred[j - 1]:
                a.correct += 1
            else:
                a.substitutions.append((truth[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            a.deletions += 1
            i -= 1
        else:
            a.insertions += 1
            j -= 1
    return a


def score(truth: str, pred: str) -> dict:
    """Per-string record: counts that aggregate by summation (CER = edits / true_len)."""
    a = align(truth, pred)
    return {"true_len": len(truth), "pred_len": len(pred), "correct": a.correct, "wrong": a.wrong,
            "subs": len(a.substitutions), "ins": a.insertions, "dels": a.deletions, "edits": a.edits,
            "exact": truth == pred,
            "confusions": ";".join(f"{t}>{p}" for t, p in a.substitutions)}


def aggregate(records) -> dict:
    """Character accuracy, CER, string accuracy, precision of emitted characters and miss rate."""
    import pandas as pd
    r = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    true_len, pred_len = r.true_len.sum(), r.pred_len.sum()
    return {
        "n": len(r),
        "char_acc": r.correct.sum() / true_len,                  # correct / true characters
        "cer": r.edits.sum() / true_len,
        "string_acc": r.exact.mean(),
        "char_precision": r.correct.sum() / max(pred_len, 1),    # correct / emitted characters
        "miss_rate": r.dels.sum() / true_len,
    }


def top_confusions(records, k: int = 10) -> list[tuple[str, int]]:
    c = Counter()
    for s in records["confusions"]:
        if s:
            c.update(s.split(";"))
    return c.most_common(k)
