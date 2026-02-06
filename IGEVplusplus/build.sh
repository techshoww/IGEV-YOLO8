# RT
# pulsar2 build --input rt1.onnx \
#                 --config config_u16.json \
#                 --output_dir build-output-rt-u16-ax637 \
#                 --output_name rt_sceneflow.axmodel \
#                 --target_hardware AX637 \
#                 --npu_mode NPU1 
#                 # --compiler.check 1 \
#                 # --compiler.check_rtol 1e-3


pulsar2 build --input rt_sceneflow.onnx \
                --config config_u16.json \
                --output_dir build-output-rt-u16-ax650 \
                --output_name rt_sceneflow.axmodel \
                --target_hardware AX650 \
                --npu_mode NPU3 \
                --compiler.check 1 \
                --compiler.check_rtol 1e-3