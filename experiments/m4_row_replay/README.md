# Base M4 row selection against the default tiled scorer

Patch [bcc474b](https://github.com/DDLC-Monika/DeepInfer-Mac/commit/bcc474bebd77c9230db96c0ffeac735d9456ed28) merges d76d7e3. See the [review reproducer](https://github.com/haoruilee/DeepInfer-Mac/pull/42#pullrequestreview-6522610985). On the earlier patch e740b37, the 16-row examples at 16,385 and 131,073 keys both lost ID 511 in all rows. The default scored the final key as zero. Both the old row scorer and its block reference returned BF16 bits 0x3280. The queue now scores the final incomplete SLC slab once with the original MLX geometry before slicing by row. Only complete SLC slabs go through the existing fused kernel. The prior [measurements](https://github.com/DDLC-Monika/DeepInfer-Mac/tree/2007325623511135fb9b7cbc25ed2d0acf032b78/experiments/m4_row_replay) used a different patch and comparator.

## Reproduce

Run these commands from this branch's root. Use a fresh environment without an installed copy of DeepInfer-Mac and with all DEEPINFER_* overrides unset. The system used a base Apple M4 with 10 GPU cores, 24 GiB unified memory, macOS 26.5.1, Python 3.12.15, MLX 0.32.4 and NumPy 2.5.4. The script caps the MLX allocator cache at 192 MiB. The largest default calls need about 4.1 GiB of additional active MLX allocation.

```sh
isolate=$(mktemp -d)
mkdir -p "$isolate/deepinfer_mac/model" "$isolate/tests"
for module in flash_indexer_mlx ops _m5_exact_tiles packed_kv model
do
  cp "deepinfer_mac/model/$module.py" "$isolate/deepinfer_mac/model/"
done
cp experiments/unpack_frontier_captures.py "$isolate/"
cp tests/test_m4_row_topk.py tests/test_m4_max_dense.py tests/test_m4_radix_split.py tests/test_flash_indexer.py "$isolate/tests/"
export PYTHONPATH="$isolate"
dir=experiments/m4_row_replay
python -m pytest -q "$isolate/tests" -k 'not distributed_index_topk and not yoco_skipped_source'
python "$dir/edges.py"
python "$dir/replay.py" > run-a.jsonl
python "$dir/replay.py" --reverse > run-b.jsonl
python "$dir/summarize.py" run-a.jsonl run-b.jsonl
```

To check the attached logs without running MLX, use `python3 experiments/m4_row_replay/summarize.py experiments/m4_row_replay/a.jsonl experiments/m4_row_replay/b.jsonl`. Each cell in its output gives median milliseconds and maximum added MiB, separated by a slash, for process A and process B.

## Evidence

Five existing layer 2 captures and five query prefixes of the longest capture were each replayed with and without candidate blocks. Every case begins with one untimed invocation per method. Eight timed rounds alternate the order of the methods. The second process reverses the case and output order. Each invocation runs the complete indexer and materializes all requested IDs. Input reconstruction, transfers to NumPy, comparisons and log writing are excluded from the timers. Peak added memory subtracts the active allocation at the call boundary from MLX's peak. It includes temporary buffers and may vary with deferred release.

All 1,024 timed invocations produced the archived ordered token IDs. Both token and candidate outputs, when requested, matched the first default tiled call of the same case. Dual runs use the same layer 2 inputs with the candidate-source interface. These are isolated indexer results. They do not measure end-to-end throughput or the full model. The isolated suite passed 95 cases. The two excluded tests need an external model or a distributed test setup. An additional 49 tail widths in edges.py passed on the same M4, including 0, 1 and 16,383. The widths cover the complete range of remainders modulo 32 and a selection of larger tails.

| Comparator | Lower row median | Median time saved across case medians |
| --- | --- | --- |
| Stock tiled | 40 of 40 | 34.96% |
| Low-memory block | 39 of 40 | 15.84% |
| Block-first on eligible dual cases | 8 of 8 | 8.80% |

At 256 × 16,512 tokens, process A took 16.55 ms vs 16.06 ms for block. For 256 × 262,272 with both outputs, block-first used less additional active MLX memory at 27.03 MiB vs up to 137.75 MiB. Concatenating the tail has a cost. The row path stays opt-in.

OpenAI Codex implemented and tested the patch and prepared the results at the account owner's request.
