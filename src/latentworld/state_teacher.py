"""Current/latest world-state Teacher; temporal retrieval remains an extension."""
from .binding_model import fact_records
from .flow_data import layout_records
from .temporal_model import TemporalTeacher


def state_records(context, events, now):
    # Static furniture/room semantics are public evidence, including at prefix zero.
    # They never contain object states. No simulator labels or queries are accepted.
    facts = fact_records(context, events, now)
    layout = [dict(record, fact=None, event_time=None) for record in layout_records(context)]
    return layout + facts


class StateHistoryTeacher(TemporalTeacher):
    """Same 128×512 compression and shared clock; only current/last_seen losses."""
    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder, compressed=True)

    def forward(self, context, events, now):
        return self.encode_records(state_records(context, events, now))
