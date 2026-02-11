# RT

# ===============================
# === build axmodel for AX650 ===
# ===============================
pulsar2 build --input rt_sceneflow.onnx \
                --config config_u16.json \
                --output_dir build-output-rt-u16-ax650 \
                --output_name rt_sceneflow.axmodel \
                --target_hardware AX650 \
                --npu_mode NPU3 \
                --compiler.check 1 \
                --compiler.check_rtol 1e-3

# ===============================
# === build axmodel for AX637 ===
# ===============================

# ----------------------------
# --- THIS METHOD MAY FAIL ---
# ----------------------------
# pulsar2 build --input rt1.onnx \
#                 --config config_u16.json \
#                 --output_dir build-output-rt-u16-ax637 \
#                 --output_name rt_sceneflow.axmodel \
#                 --target_hardware AX637 \
#                 --npu_mode NPU1 
#                 # --compiler.check 1 \
#                 # --compiler.check_rtol 1e-3

# method1: devide it into 3 models to compile. See branch ax637-rt for details.
#          git checkout ax637-rt

# method2: 1 model -- use quant_axmodel from ax650 compilation
pulsar2 build --input ./build-output-rt-u16-ax650/quant/quant_axmodel.onnx \
                --config ./config_u16.json \
                --output_dir build-output-637-with-quantaxmodel \
                --model_type QuantAxModel \
                --output_name ax637_from_quant_axmodel.axmodel \
                --target_hardware AX637
