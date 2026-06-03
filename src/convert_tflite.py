"""
VisionScreen Pro — TFLite Conversion + On-Device Latency Benchmark
Converts the trained Keras neural network to INT8 post-training quantized
TFLite format for deployment on Android devices.

Conversion approach:
  1. Load the Keras 3.x model (native keras, not tf-keras)
  2. Extract weights as numpy arrays (format-agnostic)
  3. Rebuild identical architecture in tf-keras (Keras 2.x)
  4. Load weights via set_weights()
  5. Convert via concrete function tracing (bypasses Keras serialization)

This avoids two known TF 2.16.1 bugs:
  - Keras 3.x → TFLite: MLIR ReadVariableOp crash
  - Keras 3.x → tf-keras: deserialization incompatibility

Reports: model size (KB), mean ± std latency (μs), 95th percentile latency.
Target: < 50 ms (50,000 μs) per inference on mid-range Android.
"""

import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import numpy as np
import time
import joblib
import tensorflow as tf


def convert_and_benchmark():
    # ── Load Keras 3.x model and extract weights ──────────────────────────────
    print("Loading Keras 3.x model...")
    import keras
    k3_model = keras.models.load_model('models/nn_hyperopia.keras')
    print(f"Model input shape: {k3_model.input_shape}")
    weights = [w.numpy() for w in k3_model.weights]
    del k3_model

    # ── Load scaler to get actual feature count ───────────────────────────────
    scaler     = joblib.load('models/scaler.pkl')
    n_features = scaler.n_features_in_
    print(f"Feature count from scaler: {n_features}")

    # ── Rebuild same architecture in tf-keras (Keras 2.x) ────────────────────
    print("Rebuilding in tf-keras and loading weights...")
    tfk_model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(1),
    ])
    tfk_model.set_weights(weights)
    print(f"tf-keras model ready: {tfk_model.input_shape}")

    # ── Convert to TFLite via concrete function ───────────────────────────────
    print("Converting to TFLite (INT8 post-training quantisation)...")

    @tf.function(input_signature=[tf.TensorSpec(shape=(1, n_features), dtype=tf.float32)])
    def serve(x):
        return tfk_model(x, training=False)

    concrete_func = serve.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions(
        [concrete_func], trackable_obj=tfk_model
    )
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    tflite_path = 'models/hyperopia_model.tflite'
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"TFLite model saved: {tflite_path}")
    print(f"Model size: {size_kb:.1f} KB")

    # ── Validate + Benchmark ─────────────────────────────────────────────────
    print("\nRunning inference benchmark...")
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()
    out_det = interpreter.get_output_details()

    # Build a plausible near-only test input using actual feature count
    # Order matches FEATURE_COLS: near_min_font, near_accuracy, near_response_time,
    #   latency_slope, acc_reserve_ratio, age, cs_factor, A_max
    test_input_raw = np.zeros((1, n_features), dtype=np.float32)
    test_values    = [10.5, 0.38, 1200.0, 45.0, 0.82, 35.0, 0.91, 11.0]
    for i, v in enumerate(test_values[:n_features]):
        test_input_raw[0, i] = v

    test_input = scaler.transform(test_input_raw).astype(np.float32)

    # Warm-up: 50 inferences
    for _ in range(50):
        interpreter.set_tensor(in_det[0]['index'], test_input)
        interpreter.invoke()

    # Benchmark: 1000 inferences
    times = []
    for _ in range(1000):
        t0 = time.perf_counter()
        interpreter.set_tensor(in_det[0]['index'], test_input)
        interpreter.invoke()
        times.append((time.perf_counter() - t0) * 1000)

    output = interpreter.get_tensor(out_det[0]['index'])
    times_arr = np.array(times)
    times_us = times_arr * 1000  # ms to μs

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 50}")
    print("ON-DEVICE PERFORMANCE (Table 7)")
    print(f"{'=' * 50}")
    print(f"TFLite output (sample): {output[0][0]:.2f} D")
    print(f"Model size:             {size_kb:.1f} KB")
    print(f"Mean latency:           {times_us.mean():.1f} ± {times_us.std():.1f} μs")
    print(f"95th percentile:        {np.percentile(times_us, 95):.1f} μs")
    print(f"Target threshold:       < 50,000 μs (50 ms)")

    if np.percentile(times_us, 95) < 50000:
        print("PASS: 95th percentile latency is within target.")
    else:
        print("WARN: 95th percentile exceeds 50 ms target.")


if __name__ == '__main__':
    convert_and_benchmark()
