# Base M4 row selection replay

This branch contains patch `e740b37` against `cfabcb3`, the driver and two raw logs. Each log holds 50 groups of six timed calls. To verify the dispatch paths, ID mismatch counters, per-trial allocation arithmetic and reported medians, run the following from the root of this branch.

```sh
python3 experiments/m4_row_replay/summarize.py experiments/m4_row_replay/{a,b}.jsonl
```

## Reproduce on Apple M4

Use a fresh environment without a separate installation of this package or any `DEEPINFER_*` overrides. The measurements used Apple M4 (10 GPU cores), 24 GiB unified memory, internal SSD, macOS 26.5.1, Python 3.12.15, MLX 0.32.4 and NumPy 2.5.4. The driver sets the MLX cache limit to 192 MiB. The commands below load the indexer and its dependencies without importing the full engine.

```sh
isolate=$(mktemp -d)
mkdir -p "$isolate/deepinfer_mac/model"
cp deepinfer_mac/model/{flash_indexer_mlx,ops,_m5_exact_tiles,packed_kv,model}.py "$isolate/deepinfer_mac/model/"
cp experiments/unpack_frontier_captures.py "$isolate/"
PYTHONPATH="$isolate" python experiments/m4_row_replay/replay.py > run-a.jsonl
PYTHONPATH="$isolate" python experiments/m4_row_replay/replay.py --reverse > run-b.jsonl
python experiments/m4_row_replay/summarize.py run-a.jsonl run-b.jsonl
```

Use bash or zsh for brace expansion. The captures under `paper/logs/night18/captures` must be present. The original [aligned-only patch logs](https://github.com/DDLC-Monika/DeepInfer-Mac/tree/75d17bb2411f08ae57f583fa49c8024768020c24/experiments/m4_row_replay) are preserved separately.

## What is compared

* Five Layer 2 captures run unchanged. Five more cases take the first 17, 33, 63, 131 and 255 queries from the 524288 capture. Each prefix retains the original keys, per-row visibility, query weights and archived Top-512 for the selected rows.
* Every trial compares the ordered token IDs with the archive and the existing block implementation. Dual-output runs feed the same Layer 2 inputs into the candidate-source interface and compare all 2,048 block IDs per row against the block implementation. There is no independent Layer 20 block oracle in these captures.
* Each process warms each arm once and alternates arm order. Process B reverses the case order and the order of output configurations. The primary comparison uses the low-memory block arm. Default tiled scoring runs for inputs with fewer than six million query-key pairs before trimming. The block-first arm runs on aligned dual-output cases.
* Timing covers `run_flash_indexer` through synchronization of all returned IDs. It excludes unpacking, host conversion and checks. Added MiB is the peak increase over active MLX bytes at entry. Deferred frees can change this number. These measurements cover only the indexer.
* The 255-row prefix reduced maximum added memory for two outputs from 401.2 to 59.1 MiB across the runs. The effect varies with the input. At 33 rows it grew from 18.9 to 19.3 MiB. For the full 256-row 524288 dual-output capture, block-first used 27.0 MiB and the row path used 41.1 MiB.

OpenAI Codex implemented the change, ran the measurements and prepared the report at the account owner's request.
