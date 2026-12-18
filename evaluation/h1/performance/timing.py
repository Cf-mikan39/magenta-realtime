"""Explicit spans for external tooling and future opt-in candidates only."""
from contextlib import contextmanager
import math
import time

FIELDS = ('model_load', 'image_preprocessing', 'vlm_response', 'image_encoder',
          'projection_mlp', 'musiccoca', 'mapper', 'tag_average', 'rvq',
          'conditioning_total', 'mrt2_generation', 'wav_export', 'end_to_end')


def seconds(value):
    if value is None:
        return None
    if isinstance(value, bool) or not math.isfinite(float(value)) or value < 0:
        raise ValueError('Expected finite nonnegative measured seconds')
    return float(value)


def rtf(elapsed, audio_seconds):
    if elapsed is None:
        return None
    elapsed = seconds(elapsed)
    if not math.isfinite(float(audio_seconds)) or audio_seconds <= 0:
        raise ValueError('Positive audio duration required for RTF')
    return elapsed / audio_seconds


@contextmanager
def span(record, name, clock=time.perf_counter_ns):
    """No synchronization. Do not sum nested spans as disjoint stage times."""
    start = clock()
    try:
        yield
    finally:
        record[name] = seconds((clock() - start) / 1e9)

