"""Compare exact-PTS decoding across batch sizes in separate processes."""

import hashlib, json, resource, subprocess, sys, time
from pathlib import Path
from animender import dataset
from animender.sr_sources import BASE, catalog, index
from animender.decode import decode


def measure(path, times, batch):
    start = time.monotonic()
    digest = hashlib.sha256()
    for j in range(0, len(times), batch):
        a = decode(path, times[j : j + batch])
        for frame in a:
            digest.update(memoryview(frame))
        del frame
        del a
    return dict(
        batch=batch,
        sha256=digest.hexdigest(),
        fps=len(times) / (time.monotonic() - start),
        python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        child_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    )


def run():
    rows = catalog()
    uid = next(
        x["id"]
        for x in dataset.read(BASE / "selection.json")["book"]["clips"]
        if x["baseline"]
    )
    report = {}
    for s in (360, 540, 720, 1080):
        row = rows[uid][s]
        z = index(row)
        i = len(z["status"]) // 4
        times = z["lq_pts_us"][i : i + 12].tolist()
        times = [times[j] for j in (2, 0, 1, 2, 7, 3, 5, 10, 4, 11, 10)]
        path = row["lq_paths"][int(z["lq_part"][i])]
        results = [
            json.loads(
                subprocess.check_output(
                    [sys.executable, "-m", "scripts.bench_sr_decode", "--worker"],
                    input=json.dumps([path, times, n]).encode(),
                )
            )
            for n in (1, 4, 8)
        ]
        if len({r["sha256"] for r in results}) != 1:
            raise ValueError("pixel mismatch")
        report[str(s)] = dict(uid=uid, pts=times, results=results)
        print(s, results, flush=True)
    dataset.atomic(Path("runs/p9/decode.json"), report)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(measure(*json.load(sys.stdin))))
    else:
        run()
