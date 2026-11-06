"""Second energy estimator: process CPU-time x per-core TDP.

energy_J = cpu_time_s * (tdp_w / physical_cores)

CPU time is user+system time of this process (and reaped children) from
psutil, so idle time and other processes are excluded. This is an upper-bound
style model: it assumes every busy core draws its full TDP share.
"""
J_PER_KWH = 3.6e6
DEFAULT_TDP_W = 65.0  # AMD Ryzen 5 5500, the measurement machine


def per_core_tdp_w(tdp_w, physical_cores):
    """Watts attributed to one fully busy core."""
    if tdp_w <= 0 or physical_cores < 1:
        raise ValueError("tdp_w must be > 0 and physical_cores >= 1")
    return tdp_w / physical_cores


def cpu_time_to_kwh(cpu_time_s, tdp_w, physical_cores):
    """Convert CPU seconds to kWh using the per-core TDP share."""
    if cpu_time_s < 0:
        raise ValueError("cpu_time_s must be >= 0")
    return cpu_time_s * per_core_tdp_w(tdp_w, physical_cores) / J_PER_KWH


def process_cpu_time():
    """User+system CPU seconds of this process and its reaped children."""
    import psutil
    t = psutil.Process().cpu_times()
    return t.user + t.system + t.children_user + t.children_system


def physical_core_count():
    import psutil
    return psutil.cpu_count(logical=False) or psutil.cpu_count() or 1


class CpuTimeEstimator:
    """start()/stop() around a workload; stop() returns kWh."""

    def __init__(self, tdp_w=DEFAULT_TDP_W, physical_cores=None,
                 clock=process_cpu_time):
        self.tdp_w = tdp_w
        self.physical_cores = physical_cores or physical_core_count()
        self._clock = clock
        self._start = None
        self.cpu_time_s = 0.0
        self.energy_kwh = 0.0

    def start(self):
        self._start = self._clock()

    def stop(self):
        if self._start is None:
            raise RuntimeError("stop() called before start()")
        self.cpu_time_s = self._clock() - self._start
        self.energy_kwh = cpu_time_to_kwh(
            self.cpu_time_s, self.tdp_w, self.physical_cores)
        self._start = None
        return self.energy_kwh
