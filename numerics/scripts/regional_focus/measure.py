"""Write one public receipt per experiment, including failures and reference costs."""

from base import ROOT, np
import json, resource, time, sys
from pathlib import Path


def serialize(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


class Journal:
    def __init__(self, path):
        self.path = Path(path)
        self.rows = []
        self.start = time.process_time()
        self.child_start = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.wall = time.monotonic()
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def call(self, label, fn, **meta):
        start = time.process_time()
        row = dict(label=label, **meta)
        self.rows.append(row)
        try:
            result = fn()
            row["status"] = "ok"
            return result
        except Exception as e:
            row.update(status="failed", error=repr(e))
            raise
        finally:
            row["cpu_s"] = time.process_time() - start

    def close(self):
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        child = (usage.ru_utime + usage.ru_stime) - (
            self.child_start.ru_utime + self.child_start.ru_stime
        )
        self.path.write_text(
            json.dumps(
                dict(
                    rows=self.rows,
                    cpu_s=time.process_time() - self.start + child,
                    child_cpu_s=child,
                    wall_s=time.monotonic() - self.wall,
                    peak_process_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    / (2**20 if sys.platform == "darwin" else 1024),
                    provider_calls=0,
                ),
                default=serialize,
                allow_nan=False,
                separators=(",", ":"),
            )
            + "\n"
        )


def run(main):
    j = Journal(sys.argv[1])
    try:
        main(j)
    finally:
        j.close()
