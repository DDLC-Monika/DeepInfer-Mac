"""Check the two raw M4 row replay logs, then print grouped medians and allocation peaks."""

import json
from pathlib import Path
from statistics import median
import sys


ROUTES = dict(default="tiled", row="m4_row_topk", block="block", block_first="l20_block_first")


def load(path):
    groups = {}
    count = 0
    modes = {}
    for line in path.read_text().splitlines():
        x = json.loads(line)
        tag = x["file"], x["rows"], x["effective_keys"], x["dual_output"]
        group = groups.setdefault(tag, {})
        mode = x["mode"]
        assert mode not in group and mode in ROUTES
        trials = x["trials"]
        assert len(trials) == 8
        assert len({len(t["tiled_mismatches"]) for t in trials}) == 1
        expected = [0, 0] if tag[3] else [0]
        for t in trials:
            assert t["capture_id_mismatches"] == 0 and t["tiled_mismatches"] == expected
            assert t["path"] == [ROUTES[mode]]
            assert t["ms"] > 0 and t["peak_bytes"] >= t["start_bytes"] >= 0
            assert t["peak_bytes"] - t["start_bytes"] == t["added_bytes"]
        assert round(median(t["ms"] for t in trials), 4) == x["median_ms"]
        for kind in ("added", "peak"):
            assert round(max(t[kind + "_bytes"] for t in trials)/2**20, 3) == x["max_" + kind + "_MiB"]
        count += len(trials)
        modes[mode] = modes.get(mode, 0) + len(trials)
        group[mode] = x
    assert len(groups) == 20
    assert len({tag[0] for tag in groups}) == 5
    for name, rows, keys, dual in groups:
        assert (name, rows, keys, not dual) in groups
        known = {"default", "row", "block"}
        if dual and keys % 32 == 0:
            known.add("block_first")
        assert groups[(name, rows, keys, dual)].keys() == known
    return groups, count, modes


def summarize(paths):
    runs = [load(path) for path in paths]
    a, b = [r[0] for r in runs]
    assert a.keys() == b.keys()
    print("Timed calls", sum(r[1] for r in runs), "per-process counts", *(r[2] for r in runs))
    for mode in ("default", "block", "block_first"):
        rows = []
        for run in (a, b):
            for tag, choice in run.items():
                if mode in choice:
                    rows.append(100 * (1 - choice["row"]["median_ms"] / choice[mode]["median_ms"]))
        print(f"{mode} vs row, median time saved {median(rows):.2f}%, "
              f"wins {sum(1 for z in rows if z > 0)}/{len(rows)}, range {min(rows):.2f}..{max(rows):.2f}%")
    for tag in a:
        def entry(k):
            return " ".join(f'{v[k]["median_ms"]:.2f}/{v[k]["max_added_MiB"]:.2f}'
                            for v in (a[tag], b[tag]))
        print(tag[1], tag[2], "dual" if tag[3] else "token",
              " | ".join(f"{m} {entry(m)}" for m in a[tag]))


if __name__ == "__main__":
    summarize([Path(s) for s in sys.argv[1:]])
