from deblur36.eval.metrics import aggregate, align, score, top_confusions


def test_alignment_counts_each_error_type():
    a = align("B8OQ", "88OQ")            # one substitution
    assert (a.correct, a.substitutions, a.insertions, a.deletions) == (3, [("B", "8")], 0, 0)
    a = align("ABC", "ABXC")             # one insertion
    assert (a.correct, a.wrong, a.deletions) == (3, 1, 0)
    a = align("ABCD", "ABD")             # one deletion (a miss, not a wrong prediction)
    assert (a.correct, a.wrong, a.deletions) == (3, 0, 1)
    assert align("", "").edits == 0 and align("AB", "").deletions == 2


def test_aggregate_and_confusions():
    recs = [score("B8", "88"), score("OQ", "OQ"), score("ABCD", "")]
    m = aggregate(recs)
    assert m["char_acc"] == 3 / 8 and m["cer"] == 5 / 8 and m["string_acc"] == 1 / 3
    assert m["miss_rate"] == 4 / 8 and m["char_precision"] == 3 / 4
    import pandas as pd
    assert top_confusions(pd.DataFrame(recs)) == [("B>8", 1)]
