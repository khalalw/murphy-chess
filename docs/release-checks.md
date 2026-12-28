# Murphy 1 release checks

The classifier retains its original tree order, floating-point thresholds, feature order and internal format identifier. The working name was G-slim. Only the file name changed.

| Check | Result |
|---|---|
| Model size | 150,165 bytes |
| SHA-256 | `7d262056ce0ce32f21efc48e40c061da58780778293521f356c127cf7c3ccb52` |
| Original model and pass marks | `5b3f72c` |
| Original holdout report | `7727967` |
| Original and current Git blob | `844ef4338279aff07fd31682a89c9ca703441f3f` |

The [Python reader](../murphy/frozen.py) and the original JSON reader from `7727967` produced bit-for-bit identical probabilities for **487,393 October positions**. Both used the seven original precomputed features in their saved order. The maximum absolute difference was **0**. The SHA-256 of either probability vector as contiguous little-endian binary64 values was `e08587a117a2475d6244887285c8ce37254bfcf14cddb1d9b4884edbc5b0dd12`.

The [Swift reader](../Swift/Murphy1.swift) and Python reader each differed from the original scikit-learn reference by at most 1.6653345369377348 × 10⁻¹⁶. That comparison measures rounding across implementations. The model file and Python JSON predictions remained identical across the rename.

The original run record ties all 96,951 saved November predictions to the same model SHA-256. The release check used the file and run metadata only. It did not repeat the holdout evaluation or train a new classifier. The [November tables and images](november-2026.md) retain their original results.

## Verify the asset

From the repository root, run the following command on macOS or Linux with Python 3.12.

```sh
python -c 'import hashlib, pathlib; print(hashlib.sha256(pathlib.Path("models/murphy-1.json").read_bytes()).hexdigest())'
```

The [model card](../MODEL_CARD.md) documents the seven features. The [October report](october-2026.md#swift-export-and-parity) includes the optional export and Swift verification steps for a separate reproduction.
