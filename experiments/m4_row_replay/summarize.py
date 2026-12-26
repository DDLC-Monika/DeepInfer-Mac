"""Check paired raw replay logs and print median ms and maximum added MiB per arm."""
import json
import sys
from statistics import median


def read(file):
    results = {}
    paths = {"block": "block", "row": "m4_row_topk", "block_first": "l20_block_first", "default": "tiled"}
    with open(file, encoding="utf-8") as stream:
        for line in stream:
            data = json.loads(line)
            mode, dual = data["mode"], data["dual_output"]
            key = (data["file"], data["rows"], data["effective_keys"], dual, mode)
            samples = data["trials"]
            if key in results or len(samples) != 6:
                raise ValueError(("missing samples or duplicate group", key))
            for sample in samples:
                if sample["path"] != [paths[mode]]:
                    raise ValueError(("unexpected path", key, sample))
                if sample["capture_id_mismatches"] or sample["block_mismatches"] != [0] * (1 + dual):
                    raise ValueError(("ordered ID mismatch", key, sample))
                if sample["peak_bytes"] - sample["start_bytes"] != sample["added_bytes"]:
                    raise ValueError(("inconsistent memory record", key, sample))
            ms = round(median(t["ms"] for t in samples), 4)
            mib = round(max(t["added_bytes"] for t in samples) / 2**20, 3)
            if (ms, mib) != (data["median_ms"], data["max_added_MiB"]):
                raise ValueError(("inconsistent summary", key))
            results[key] = f"{ms:6.1f} {mib:6.1f}"
    return results


if __name__ == "__main__":
    a, b = map(read, sys.argv[1:] or ["a.jsonl", "b.jsonl"])
    if len(a) != 50 or a.keys() != b.keys():
        raise ValueError("expected two matching sets of 50 groups")
    print("rows    keys outputs mode             A ms  A MiB   B ms  B MiB")
    for group in a:
        name, rows, keys, dual, mode = group
        print(f"{rows:4} {keys:7} {1+dual:7} {mode:14} {a[group]} {b[group]}")
