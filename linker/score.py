"""Linker P/R/F1 scoring."""
from collections import defaultdict
from linker.types import LinkResult, GoldSpan


def score(predictions: list[LinkResult], gold: list[GoldSpan]) -> dict:
    """Compute precision, recall, F1 over (node_id, type_label) tuples.

    Triple-stated methodology (verbatim in lab-spec.md, lab guide page, and
    this docstring):

    - Predictions are filtered to the gold span set (same doc_id, start, end)
      before scoring; predictions on spans absent from gold are dropped.
    - A span is a true positive iff the predicted (node_id, type_label)
      EXACTLY matches gold AND gold is non-NIL.
    - A prediction of a wrong (node_id, type_label) on a non-NIL gold is a
      false positive AND a false negative on that span.
    - A NIL prediction on a non-NIL gold is a false negative only.
    - A non-NIL prediction on a NIL gold is a false positive only.
    - A NIL prediction on a NIL gold is a true negative (not counted in
      precision or recall).
    - Aggregation is macro-average across documents (per-doc P/R/F1 averaged
      with equal weight per doc; docs with no gold spans are skipped).

    Returns {'precision': float, 'recall': float, 'f1': float}.
    """
    # 1. Build a gold-span index keyed by (doc_id, start, end) for fast lookup.
    gold_index: dict[tuple, GoldSpan] = {}
    for g in gold:
        gold_index[(g.doc_id, g.start, g.end)] = g

    # Group gold spans by doc_id
    gold_by_doc: dict[str, list[GoldSpan]] = defaultdict(list)
    for g in gold:
        gold_by_doc[g.doc_id].append(g)

    # 2. Filter predictions to the gold span set per the methodology.
    pred_by_doc: dict[str, dict[tuple, LinkResult]] = defaultdict(dict)
    for p in predictions:
        key = (p.doc_id, p.start, p.end)
        if key in gold_index:
            pred_by_doc[p.doc_id][key] = p

    doc_precisions: list[float] = []
    doc_recalls: list[float] = []
    doc_f1s: list[float] = []

    # 3. For each doc_id in gold, accumulate TP / FP / FN per the rules above
    #    (TN-NIL is informational only — not in P or R).
    for doc_id, doc_golds in gold_by_doc.items():
        if not doc_golds:
            continue

        tp = fp = fn = 0
        pred_map = pred_by_doc.get(doc_id, {})

        for g in doc_golds:
            key = (g.doc_id, g.start, g.end)
            gold_is_nil = (g.gold_node_id is None)
            pred = pred_map.get(key)
            pred_is_nil = (pred is None or pred.predicted_node_id is None)

            if gold_is_nil and pred_is_nil:
                # TN — not counted in P or R
                continue
            elif not gold_is_nil and not pred_is_nil:
                # Both non-NIL: check exact match on (node_id, type_label)
                if (pred.predicted_node_id == g.gold_node_id and
                        pred.predicted_type_label == g.gold_type_label):
                    tp += 1
                else:
                    fp += 1
                    fn += 1
            elif not gold_is_nil and pred_is_nil:
                # NIL prediction on non-NIL gold -> FN only
                fn += 1
            else:
                # Non-NIL prediction on NIL gold -> FP only
                fp += 1

        # 4. Compute per-doc P, R, F1 (with 0/0 convention: P=R=F1=0 when the
        #    denominator is 0; skip docs with no gold spans entirely).
        p_denom = tp + fp
        r_denom = tp + fn

        prec = tp / p_denom if p_denom > 0 else 0.0
        rec  = tp / r_denom if r_denom > 0 else 0.0
        f1   = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        doc_precisions.append(prec)
        doc_recalls.append(rec)
        doc_f1s.append(f1)

    # 5. Macro-average the per-doc metrics; return the dict.
    n = len(doc_precisions)
    if n == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "precision": sum(doc_precisions) / n,
        "recall":    sum(doc_recalls)    / n,
        "f1":        sum(doc_f1s)        / n,
    }