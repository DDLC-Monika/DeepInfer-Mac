"""Extra comparisons to tiled dispatch for the review reproducer on a base M4."""
import os
import mlx.core as mx
import numpy as np
from deepinfer_mac.model import flash_indexer_mlx as ix


def check(r, tail):
    n = 16384 + tail
    rng = np.random.default_rng(10*r + n)
    def bf(*shape):
        return mx.array(rng.standard_normal(shape, dtype=np.float32), dtype=mx.bfloat16)
    q, w, k = bf(r+1, 32, 128)[1:], bf(r+1, 32)[1:], bf(n+1, 128)[1:]
    q[0] = 0
    q[0, 0, 0] = 1
    q[0, 0, 64:66] = 1
    w[0] = 0
    w[0, 0] = 1
    k[:, 0] = 0
    k[:, 64:66] = 0
    k[:511, 0] = 1
    k[511, 0] = 2**-27
    k[-1, 0], k[-1, 64], k[-1, 65] = 1, -1, 2**-26
    v = mx.array(np.resize([n, 0, n-1, 512, 16384, 16385, n//2, 1, n], r), mx.int32)
    v = mx.minimum(v, n)
    scores = ix._dense_slc_scores(q, w, k)
    ti = ix.radix_topk_sorted(scores, v, 512)
    bi = ix.select_candidate_block_ids(scores, v, 2048, 8)
    t, b = ix._m4_row_topk(q, w, v, k, True)
    np.testing.assert_array_equal(np.asarray(t), np.asarray(ti))
    np.testing.assert_array_equal(np.asarray(b), np.asarray(bi))
    return n


if __name__ == "__main__":
    assert not any(k.startswith("DEEPINFER_") for k in os.environ)
    mx.set_cache_limit(192 << 20)
    sizes = list(range(33)) + [63, 64, 65, 94, 127, 128, 129, 511, 512, 513, 1023, 2047, 4096, 8191, 8193, 16383]
    for i, width in enumerate(sizes):
        n = check((16, 17, 31, 32, 33)[i%5], width)
    print(len(sizes), "widths including the 16,383-key tail. Both outputs matched.")
