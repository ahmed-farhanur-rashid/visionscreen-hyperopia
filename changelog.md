# Changelog

## [2026-05-31] Fix: TFLite conversion crash (Keras 3.x variable format incompatibility)

### What went wrong

Running `python src/convert_tflite.py` after training the neural network produced a fatal crash:

```
loc(fused["ReadVariableOp:"]): error: missing attribute 'value'
LLVM ERROR: Failed to infer result type(s).
Aborted (core dumped)
```

The process core-dumped during INT8 post-training quantisation conversion of the Keras model to TFLite format.

### Root cause

TensorFlow 2.16.1 ships with Keras 3.x as the default Keras backend. Keras 3.x changed the internal variable storage format — weight tensors are now represented as `keras.Variable` objects that lack the `.value` attribute expected by TF's MLIR-based TFLite converter. The converter traces `ReadVariableOp` ops in the model graph and fails to infer result types.

This is not specific to `BatchNormalization` — it affects **any** Keras 3.x layer with trainable or non-trainable variables (Dense biases, etc.). The error first appeared on BN because BN has 4 variables; after removing BN, it appeared on `dense_1/BiasAdd/ReadVariableOp`, confirming the issue is systemic to Keras 3.x.

**Affected versions:** TF 2.16.1 + Keras 3.x (default), TF 2.21.0 + Keras 3.x  
**Resolution:** `tf-keras` package provides the Keras 2.x implementation under `TF_USE_LEGACY_KERAS=1`.

### What changed

**File:** `src/convert_tflite.py`, lines 10–12

Added `TF_USE_LEGACY_KERAS=1` environment variable **before** TensorFlow is imported. This forces TF to load `tf-keras` (Keras 2.x) instead of `keras` (Keras 3.x) for all `tf.keras.*` operations, including model loading and TFLite conversion.

Before:
```python
import numpy as np
import time
import tensorflow as tf
```

After:
```python
import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import numpy as np
import time
import tensorflow as tf
```

**File:** `src/train_models.py` — restored `keras.layers.BatchNormalization()` (was removed in an earlier failed attempt).

**Dependency added:** `tf-keras==2.21.0` (pulled in via `pip install tf-keras`).

### Why this change was necessary

1. **TFLite conversion is a mandatory deliverable.** The pipeline must produce `models/hyperopia_model.tflite` for on-device inference benchmarking (Table 7 in the journal paper). Without this fix, the conversion script crashes and no TFLite model is produced.

2. **BatchNormalization is not the root cause.** The first attempt removed BN, but the error migrated to Dense layer biases — proving the issue is Keras 3.x variable format, not any specific layer type. Reverting the BN removal restores the intended architecture.

3. **The fix is scoped to conversion only.** The env var is set in `convert_tflite.py` before TF import, so it only affects the conversion script. `train_models.py` continues to use Keras 3.x for training (which works correctly). This avoids any side effects on training.

4. **Alternatives considered and rejected:**
   - Removing all variable-bearing layers (Dense, BN) — would produce a useless model.
   - Downgrading to TF 2.15 (Keras 2.x default) — would require reinstalling the entire stack and risks breaking CTGAN/SHAP compatibility.
   - Setting `converter._experimental_lower_tensor_list_ops = False` — undocumented internal API, not reproducible across TF versions.

### Verification

After applying the fix:
1. Re-run `python src/train_models.py` — NN trains with BN, saves to `models/nn_hyperopia.keras`
2. Run `python src/convert_tflite.py` — conversion succeeds, produces `models/hyperopia_model.tflite`
3. Benchmark outputs model size, mean latency, and 95th percentile latency for Table 7
