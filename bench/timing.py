import time
import numpy as np
import psutil


def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def measure(fn, warmup: int = 3, repeats: int = 15):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return np.asarray(ts)


def summarize(ts):
    q1, med, q3 = np.percentile(ts, [25, 50, 75])
    return {"t_med": med, "t_q1": q1, "t_q3": q3, "t_min": ts.min(), "t_max": ts.max()}
