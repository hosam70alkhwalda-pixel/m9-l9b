"""Disambiguation: pick a single candidate, or abstain (NIL).

Inputs to disambiguate():
  - candidates_ : the list returned by linker.candidates.candidates()
  - ner_label   : the spaCy NER label of the span (e.g., "ORG", "GPE", "FOOD")
  - doc_resolved: the list of LinkResult records already resolved in this
                  document (in document order). Used for co-occurrence
                  signal — a candidate that connects (1 hop in Cypher) to
                  an already-resolved entity is more likely correct.

Required signals (any subset whose combination cleanly resolves the
candidate set, in priority order):
  (a) Length-1 candidate list -> resolved-unique.
  (b) Type compatibility via NER_LABEL_TO_KG_TYPE -> resolved-by-type
      when exactly one candidate matches the allowed labels.
  (c) Hierarchical type compatibility via [:SUBCLASS_OF*0..] -> e.g.,
      a candidate of label :Cuisine resolves when ner_label is "FOOD"
      because :Cuisine is reachable under the type-compatible umbrella.
      reason token = "resolved-by-hierarchy".
  (d) Co-occurrence with doc_resolved entities via 1-hop Cypher MATCH:
      among the surviving candidates, prefer the one with the highest
      neighbour overlap. reason token = "resolved-by-context".
  (e) None of the above resolve -> (None, "nil-no-candidates") when
      candidates_ is empty, else (None, "nil-ambiguous").

Returns: (chosen_candidate_dict_or_None, reason_token).
"""


# NER label -> set of KG labels that are directly type-compatible.
# Learner extends this table for the full evaluation set; two seed entries
# are provided as exemplars.
NER_LABEL_TO_KG_TYPE: dict[str, set[str]] = {
    "PERSON":     {"Author"},
    "ORG":        {"Author"},
    "GPE":        {"Cuisine"},
    "FOOD":       {"Cuisine", "Ingredient"},
    "INGREDIENT": {"Ingredient"},
    "TECHNIQUE":  {"Technique"},
}


def _type_compatible_set(ner_label: str) -> set[str]:
    """Return the KG label set for a given NER label, or empty set."""
    return NER_LABEL_TO_KG_TYPE.get(ner_label, set())


def _passes_type_filter(candidate: dict, compatible: set[str]) -> bool:
    """True if any domain label of the candidate is in the compatible set."""
    return bool(set(candidate["labels"]) & compatible)


def _passes_hierarchy_filter(driver, candidate: dict, compatible: set[str]) -> bool:
    """True if any ancestor (via [:SUBCLASS_OF*0..]) has a label in compatible."""
    query = (
        "MATCH (c:Entity {id: $cand_id}) "
        "MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity) "
        "RETURN collect(labels(ancestor)) AS ancestor_labels"
    )
    with driver.session() as session:
        result = session.run(query, cand_id=candidate["id"]).single()
        if result is None:
            return False
        for label_list in result["ancestor_labels"]:
            if set(label_list) & compatible:
                return True
    return False


def _cooccurrence_overlap(driver, candidate: dict, resolved_ids: list[str]) -> int:
    """Count 1-hop neighbours of candidate that appear in resolved_ids."""
    if not resolved_ids:
        return 0
    query = (
        "MATCH (c:Entity {id: $cand_id})-[]-(neighbor:Entity) "
        "WHERE neighbor.id IN $resolved_ids "
        "RETURN count(neighbor) AS overlap"
    )
    with driver.session() as session:
        result = session.run(
            query, cand_id=candidate["id"], resolved_ids=resolved_ids
        ).single()
        return result["overlap"] if result else 0


def disambiguate(
    driver,
    candidates_: list[dict],
    ner_label: str,
    doc_resolved: list,
) -> tuple[dict | None, str]:
    """Return (chosen_candidate_or_None, reason_token).

    See the module docstring for the required signals and reason tokens.

    Implementation guidance:
      - Handle the trivial cases first (empty list, length-1 list).
      - Apply the NER_LABEL_TO_KG_TYPE filter. If exactly one candidate
        survives, return it with reason "resolved-by-type".
      - For the hierarchical case, the load-bearing Cypher shape is:
            MATCH (c:Entity {id: $cand_id})
            MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
            RETURN collect(labels(ancestor)) AS ancestor_labels
        Then check whether ancestor labels intersect the type-compatible
        set. The "*0.." length means the candidate itself counts as a
        depth-0 ancestor, so a direct match resolves here too.
      - For co-occurrence, MATCH a 1-hop neighbourhood from each candidate
        and count how many doc_resolved node ids appear in it. Highest
        count wins; ties fall through to "nil-ambiguous".
    """
    # 1. Empty candidates -> return (None, "nil-no-candidates").
    if not candidates_:
        return None, "nil-no-candidates"

    # 2. Length-1 candidates -> return (candidates_[0], "resolved-unique").
    if len(candidates_) == 1:
        return candidates_[0], "resolved-unique"

    compatible = _type_compatible_set(ner_label)

    # 3. Apply NER_LABEL_TO_KG_TYPE filter; on exactly one survivor return
    #    (survivor, "resolved-by-type").
    if compatible:
        type_survivors = [c for c in candidates_ if _passes_type_filter(c, compatible)]
        if len(type_survivors) == 1:
            return type_survivors[0], "resolved-by-type"
        working = type_survivors if type_survivors else candidates_
    else:
        working = candidates_

    # 4. Apply hierarchical traversal via [:SUBCLASS_OF*0..] over driver;
    #    on exactly one survivor return (survivor, "resolved-by-hierarchy").
    if compatible:
        hier_survivors = [
            c for c in working if _passes_hierarchy_filter(driver, c, compatible)
        ]
        if len(hier_survivors) == 1:
            return hier_survivors[0], "resolved-by-hierarchy"
        if hier_survivors:
            working = hier_survivors

    # 5. Apply co-occurrence ranking against doc_resolved;
    #    return (winner, "resolved-by-context") when there is a clear winner.
    resolved_ids = [
        lr.predicted_node_id
        for lr in doc_resolved
        if lr.predicted_node_id is not None
    ]
    if resolved_ids:
        scored = [
            (c, _cooccurrence_overlap(driver, c, resolved_ids)) for c in working
        ]
        max_overlap = max(s for _, s in scored)
        if max_overlap > 0:
            winners = [c for c, s in scored if s == max_overlap]
            if len(winners) == 1:
                return winners[0], "resolved-by-context"

    # 6. Otherwise return (None, "nil-ambiguous").
    return None, "nil-ambiguous"