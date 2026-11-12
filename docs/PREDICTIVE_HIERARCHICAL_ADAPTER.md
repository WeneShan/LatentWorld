# Predictive hierarchical SGM adapter

The previous SGM adapter pooled all HEAT records once into untyped slots.  It
was unable to pass the normal/zero/foreign memory gate.  This version makes
the compression contract explicit:

```text
full SGM state at t
    -> HEAT hidden records
    -> bound object/location/relation event tokens
    -> recursive fast memory F_t
    -> slow memory S_t
    -> Z_t = [F_t; S_t]
    -> memory-only query decoder
```

Both banks contain 32 slots of 512 dimensions by default.  The fast bank is
updated from current event records.  The slow bank receives the fast state and
public layout records through a gated update.  Neither bank has a predefined
entity-to-slot assignment.

The teacher is trained with current-query loss, one-step-ahead query loss, a
variational predictive rate penalty, a slow-update penalty, and a small HEAT
score distillation term.  HEAT scores are probabilities and are used directly
as BCE targets; they are not converted to logits.

## Query contract

The simulator contains repeated descriptions.  The public query therefore
uses description-level semantics: all locations containing an instance with
the requested description and category are positive candidates.  Private
simulator object IDs are used only while constructing the privileged graph and
never leave the extractor.

## Quality gate

The adapter must pass validation on the held-out validation scenes before it
can produce Flow targets.  The gate checks current-location accuracy, NDCG,
zero-memory and foreign-memory interventions, and `test_accessed == false`.
No Flow job consumes a failed or missing gate.
