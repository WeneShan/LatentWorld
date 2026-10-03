"""Paired evidence changes must reverse the ordering of the two answers."""
from torch.nn import functional as F


def paired_fact_change_loss(logits_a, logits_b, query, positive_a, positive_b):
    if len(positive_a) != 1 or len(positive_b) != 1 or positive_a == positive_b:
        raise ValueError('A controlled fact change requires two distinct single answers')
    a, b = query.candidates.index(positive_a[0]), query.candidates.index(positive_b[0])
    scores_a, scores_b = logits_a.flatten(), logits_b.flatten()
    return F.softplus(scores_a[b] - scores_a[a]) + F.softplus(scores_b[a] - scores_b[b])


def temporal_pair_loss(logits_a, logits_b, query_a, query_b, positive_a, positive_b):
    if (query_a.kind != 'observed_at' or query_b.kind != 'observed_at'
            or query_a.subject != query_b.subject or query_a.time != query_b.time
            or query_a.candidates != query_b.candidates or query_a.at_time >= query_b.at_time):
        raise ValueError('Temporal pair changes only the requested past time, in increasing order')
    return paired_fact_change_loss(logits_a, logits_b, query_a, positive_a, positive_b)
