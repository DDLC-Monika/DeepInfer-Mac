"""Compare ordered IDs and timing to stock tiled dispatch and the low-memory block path."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix
from unpack_frontier_captures import unpack


FILES = ("m3-layer2-32768", "m4-layer2-262144", "m4-layer2-393216",
         "m4-layer2-393216-coherent16", "m4-layer2-524288")


def configure(mode):
    for key in ("DEEPINFER_DENSE_MODE", "DEEPINFER_M4_ROW_TOPK", "DEEPINFER_L20_BLOCK_FIRST"):
        os.environ.pop(key, None)
    if mode == "row":
        os.environ["DEEPINFER_M4_ROW_TOPK"] = "1"
    elif mode == "block":
        os.environ["DEEPINFER_DENSE_MODE"] = "block"
    elif mode == "block_first":
        os.environ["DEEPINFER_L20_BLOCK_FIRST"] = "1"


def one_call(attn, q, w, v, keys):
    state = SimpleNamespace(candidate_blocks=None)
    prof = {}
    mx.synchronize()
    start_bytes = mx.get_active_memory()
    mx.reset_peak_memory()
    start = perf_counter_ns()
    ids = ix.run_flash_indexer(attn, q, w, v, keys, len(keys), state, profile=prof)
    arrays = [ids, state.candidate_blocks] if attn.is_candidate_source else [ids]
    mx.eval(*arrays)
    elapsed = (perf_counter_ns() - start) / 1e6
    peak = mx.get_peak_memory()
    info = dict(ms=round(elapsed, 4), start_bytes=start_bytes, peak_bytes=peak,
                added_bytes=peak-start_bytes, path=prof.get("dense_mode"), waits=prof.get("host_syncs", 0))
    return [np.array(a, copy=True) for a in arrays], info


def measure(path, source, reps, prefix=None):
    with np.load(path, allow_pickle=False) as data:
        q, w, keys = [mx.array(data[k]).view(mx.bfloat16) for k in ("q", "w", "keys")]
        v, truth = mx.array(data["visible"], mx.int32), data["topk"].copy()
    if prefix is not None:
        # Preserve the original history and ground truth for each selected query.
        q, w, v, truth = q[:prefix], w[:prefix], v[:prefix], truth[:prefix]
    mx.eval(q, w, v, keys)
    cfg = SimpleNamespace(index_topk=512, index_n_heads=32, index_head_dim=128,
                          candidate_block_size=8, candidate_topk_blocks=2048)
    attn = SimpleNamespace(a=cfg, uses_candidates=False, is_candidate_source=source)
    modes = ["default", "row", "block"]
    if source and int(v[-1].item()) % 32 == 0:
        modes.append("block_first")
    samples = defaultdict(list)
    ref = None
    for i in range(-1, reps):
        for mode in (modes if i < 0 or i % 2 == 0 else modes[::-1]):
            configure(mode)
            values, info = one_call(attn, q, w, v, keys)
            if ref is None:
                assert mode == "default" and info["path"] == ["tiled"]
                ref = values
            info["capture_id_mismatches"] = int(np.count_nonzero(values[0] != truth))
            info["tiled_mismatches"] = [int(np.count_nonzero(a != b)) for a, b in zip(values, ref, strict=True)]
            expected = dict(row="m4_row_topk", default="tiled", block="block", block_first="l20_block_first")
            if info["path"] != [expected[mode]]:
                raise RuntimeError(("unexpected dispatch", path.name, len(q), source, info["path"]))
            if info["capture_id_mismatches"] or any(info["tiled_mismatches"]):
                raise RuntimeError((path.name, source, mode, info))
            if i >= 0:
                samples[mode].append(info)
    for mode in modes:
        trials = samples[mode]
        print(json.dumps(dict(file=path.name, rows=len(q), keys=len(keys), effective_keys=int(v[-1].item()),
                              dual_output=source, mode=mode, median_ms=round(median(t["ms"] for t in trials), 4),
                              max_added_MiB=round(max(t["added_bytes"] for t in trials)/2**20, 3),
                              max_peak_MiB=round(max(t["peak_bytes"] for t in trials)/2**20, 3),
                              trials=trials), separators=(",", ":")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.reps < 2 or args.reps % 2:
        parser.error("use an even number of trials >= 2")
    if any(k.startswith("DEEPINFER_") for k in os.environ):
        parser.error("start with all DEEPINFER_* overrides unset")
    if mx.device_info()["device_name"] != "Apple M4" or mx.default_device() != mx.gpu:
        parser.error("run on a base M4 GPU")
    mx.set_cache_limit(192 << 20)
    with TemporaryDirectory() as tmp:
        unpack(Path("paper/logs/night18/captures"), Path(tmp))
        cases = [(name, None) for name in FILES]
        cases += [(FILES[-1], length) for length in (17, 33, 63, 131, 255)]
        for name, prefix in (cases[::-1] if args.reverse else cases):
            for dual in ((True, False) if args.reverse else (False, True)):
                measure(Path(tmp) / (name + ".npz"), dual, args.reps, prefix)
