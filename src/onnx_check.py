import onnx

# Load and check the model
#model_path = "../CNNRNNAE_MultiDim_SPATIAL_Mulu.onnx"
model_path = "../results/HB/model/hb_m_5_is_minmax_ns_1/CNNRNNAE_MultiDim_SPATIAL_5318/AE_MODEL.onnx"
#model_path = "updated_model_fixed.onnx"

model = onnx.load(model_path)
onnx.checker.check_model(model)  # Ensures the ONNX model is valid

# Print the model graph to inspect input/output
print(onnx.helper.printable_graph(model.graph))

for i in range(len(model.graph.input)):
    print(model.graph.input[i].name)


# # Load models
# model_1 = onnx.load("../results/HB/model/hb_m_5_is_minmax_ns_1/CNNRNNAE_MultiDim_SPATIAL_5318/AE_MODEL.onnx")
# model_2 = onnx.load("../CNNRNNAE_MultiDim_SPATIAL_Mulu.onnx")

# # Inspect metadata
# print("Model 1:", model_1.ir_version, model_1.producer_name)
# print("Model 2:", model_2.ir_version, model_2.producer_name)

# # Compare input/output structure
# print("Model 1 Inputs:", [inp.name for inp in model_1.graph.input])
# print("Model 2 Inputs:", [inp.name for inp in model_2.graph.input])
# print("Model 1 Outputs:", [out.name for out in model_1.graph.output])
# print("Model 2 Outputs:", [out.name for out in model_2.graph.output])

# # Extract initializers (weights)
# weights_1 = {init.name: init for init in model_1.graph.initializer}
# weights_2 = {init.name: init for init in model_2.graph.initializer}

# # Compare weights
# for name, weight in weights_1.items():
# if name in weights_2:
#     if weight.raw_data != weights_2[name].raw_data:
#         print(f"Difference in weight: {name}") 
