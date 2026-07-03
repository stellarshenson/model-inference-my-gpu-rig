# E27 - ONNX / TensorRT engine-parity scratch

Round E27 working files: the engine route for encoders - int8 QDQ calibration (H96), TRT vs torch parity, and the fp8/int8 size-crossover probe (H98).

- `prep_h96.py` - builds the calibration and fidelity input sets
- `quantize_h96.py` - modelopt int8 QDQ quantization (the ~19 min CPU-bound calibration pass)
- `calib.npz`, `fidelity_inputs.npz`, `ref_bf16.json` - calibration data, held-out fidelity inputs, bf16 reference outputs
- `run_engines.sh` - trtexec engine build + bench driver
- `trt_fidelity.py` - cosine fidelity of engine outputs vs the bf16 reference (H96 failed here: 0.764)
