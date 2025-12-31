# RT
pulsar2 build --input rt_p1.onnx \
                --config config_p1.json \
                --output_dir build-output-u16-ax637-rt_p1 \
                --output_name rt_p1.axmodel \
                --target_hardware AX637 \
                --npu_mode NPU1 


pulsar2 build --input rt_iterfn.onnx \
                --config config_iterfn.json \
                --output_dir build-output-u16-ax637-rt_iterfn \
                --output_name rt_iterfn.axmodel \
                --target_hardware AX637 \
                --npu_mode NPU1 

pulsar2 build --input rt_up.onnx \
                --config config_up.json \
                --output_dir build-output-u16-ax637-rt_up \
                --output_name rt_up.axmodel \
                --target_hardware AX637 \
                --npu_mode NPU1 
