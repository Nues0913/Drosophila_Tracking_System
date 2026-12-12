"""Release one 20 Hz control job per slot with a bounded wait for sensor callbacks."""

import math

MS = 1_000_000
PERIOD = 50 * MS


class SampleBarrier:
    """Use sensor times only for wakeup. Never edit, discard or substitute samples.

    Wake on the 10 ms simulation clock or after a sensor callback. The newest
    sample normally available by each release is at most 16.67 ms old for
    vision (30 Hz) and 10 ms old for odor/wind (50 Hz). A queued callback
    may arrive after the timer. At the deadline, use the existing controller
    and its normal validity logic even if no sensor message arrived.
    """

    def __init__(self, wait_ms, contract):
        if (
            contract.control_dt != 0.05
            or contract.vision_hz != 30
            or contract.odor_hz != 50
            or wait_ms not in (10, 20, 30, 40)
        ):
            raise ValueError("expected 20 Hz control, 30/50 Hz sensors and a 10–40 ms wait")
        self.wait = wait_ms * MS
        self.slot = 0

    def reset(self, now):
        # A reset publishes its own stop. Never replay an old pending release.
        self.slot = now // PERIOD

    def ready(self, now, stamps):
        slot = now // PERIOD
        if slot <= self.slot:
            return False
        release = slot * PERIOD
        if now - release < self.wait:
            for i, stamp in enumerate(stamps):
                if not math.isfinite(stamp):
                    return False
                age = release - round(stamp * 1e9)
                # Allow the 1 ms simulation grid and the runtime's clock tolerance.
                if age > (18 if i < 2 else 11) * MS or age < release - now - 1000:
                    return False
        # Missing an entire period remains visible as a gap in the real stamps.
        self.slot = slot
        return True
