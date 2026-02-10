# RT
# method1: 3 models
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


# method2: 1 model -- use quant_axmodel from ax650 compilation
pulsar2 build --input ./build-output-rt-u16-ax650/quant/quant_axmodel.onnx \
                --config ./config_u16.json \
                --output_dir build-output-637-with-quantaxmodel \
                --model_type QuantAxModel \
                --output_name ax637_from_quant_axmodel.axmodel \
                --target_hardware AX637
