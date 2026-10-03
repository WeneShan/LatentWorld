"""The real-data diagnostic bypasses compression; the Reader remains memory-only."""
from .real_direct_data import real_query_records, real_records
from .temporal_model import TemporalReader, TemporalTeacher


class RealDirectReader(TemporalReader):
    query_records = staticmethod(real_query_records)


class RealDirectTeacher(TemporalTeacher):
    reader_class = RealDirectReader

    def __init__(self, cfg, encoder):
        super().__init__(cfg, encoder, compressed=False)

    def set_compression(self, compressed):
        if compressed:
            raise ValueError('Compression is forbidden in the real-direct diagnostic')
        super().set_compression(False)

    def forward(self, context, events, now):
        return self.encode_records(real_records(context, events, now))
