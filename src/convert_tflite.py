"""
VisionScreen Pro — TFLite Conversion + On-Device Latency Benchmark
Converts the trained Keras neural network to INT8 post-training quantized
TFLite format for deployment on Android devices.

Reports: model size (KB), mean ± std latency (ms), 95th percentile latency.
Target: < 50 ms per inference on mid-range Android.
"""

import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import numpy as np
import time
import tensorflow as tf


def convert_and_benchmark():
    # ── Load Keras model ──────────────────────────────────────────────────────
    print("Loading Keras model...")
    model = tf.keras.models.load_model('models/nn_hyperopia.keras')
    print(f"Model input shape: {model.input_shape}")

    # ── Convert to TFLite with INT8 quantisation ──────────────────────────────
    print("Converting to TFLite (INT8 post-training quantisation)...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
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

    # Test input: 10 features matching FEATURE_COLS order
    # [near_min_font, near_accuracy, near_response_time, accuracy_gap,
    #  latency_slope, acc_reserve_ratio, age_weighted_gap, age, cs_factor, A_max]
    test_input = np.array(
        [[10.5, 0.38, 1200, 0.55, 45.0, 0.82, 0.70, 35, 0.91, 11.0]],
        dtype=np.float32,
    )

    # Warm-up: 5 inferences
    for _ in range(5):
        interpreter.set_tensor(in_det[0]['index'], test_input)
        interpreter.invoke()

    # Benchmark: 100 inferences
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        interpreter.set_tensor(in_det[0]['index'], test_input)
        interpreter.invoke()
        times.append((time.perf_counter() - t0) * 1000)

    output = interpreter.get_tensor(out_det[0]['index'])
    times_arr = np.array(times)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 50}")
    print("ON-DEVICE PERFORMANCE (Table 7)")
    print(f"{'=' * 50}")
    print(f"TFLite output (sample): {output[0][0]:.2f} D")
    print(f"Model size:             {size_kb:.1f} KB")
    print(f"Mean latency:           {times_arr.mean():.2f} ± {times_arr.std():.2f} ms")
    print(f"95th percentile:        {np.percentile(times_arr, 95):.2f} ms")
    print(f"Target threshold:       < 50 ms")

    if np.percentile(times_arr, 95) < 50:
        print("✓ PASS: 95th percentile latency is within target.")
    else:
        print("✗ WARN: 95th percentile exceeds 50 ms target.")


if __name__ == '__main__':
    convert_and_benchmark()
