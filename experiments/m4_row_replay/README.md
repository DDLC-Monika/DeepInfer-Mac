# Base M4 row selection replay

The two JSONL files contain the raw indexer-only measurements for the patch at `f496409` on top of `cfabcb3`. This evidence branch includes that patch. Each line records a capture, an output mode and a dispatch option. Its six samples exclude one warm-up. Every trial checks ordered positions against the archived Layer 2 Top-512 and an unmodified block reference. The dual-output replay uses the Layer 2 inputs to exercise the L20 interface. Its Top-2048 block reference comes from the block arm, since these captures contain no L20 block oracle.

Run from the root of this branch in a clean environment with the repository dependencies installed and without any DEEPINFER overrides.

```sh
PYTHONPATH=.:experiments python experiments/m4_row_replay/replay.py > a.jsonl
PYTHONPATH=.:experiments python experiments/m4_row_replay/replay.py --reverse > b.jsonl
```

These runs used Apple M4 (10 GPU cores), 24 GiB unified memory, internal SSD, macOS 26.5.1, Python 3.12.15, MLX 0.32.4 and NumPy 2.5.4. The measured modules were loaded from an isolated copy of the patched flash indexer, its ops dependency and the repository unpacker, without importing the engine. The cache limit was 192 MiB. Timings include the sync on all returned IDs and exclude input unpacking, oracle checks and host conversion. The maximum increase over active MLX bytes at call entry can vary with deferred frees. It measures neither process RSS nor total system memory.

Each process alternates forward and reverse arm order. The second process also reverses capture order and which output configuration runs first. The block arm is the primary comparison for long inputs. Default scoring was timed on the small matrix and the 16-query unaligned tail only. The latter still takes the tiled branch. No end-to-end speedup is implied.

OpenAI Codex implemented the change, ran the measurements and prepared this report at the account owner's request.
