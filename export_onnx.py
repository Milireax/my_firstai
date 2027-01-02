import torch
from brain import DigitClassifier

PATH = './ai_model.pth'
example_inputs = torch.randn(1, 1, 28, 28, dtype=torch.float32)

model = DigitClassifier()
model.load_state_dict(torch.load(PATH, weights_only=True, map_location="cpu"))
model.eval()

torch.onnx.export(
    model, 
    example_inputs, 
    "site/model.onnx",
    opset_version=17,
    input_names=["inputs"],
    output_names=["outputs"],
    dynamic_axes={"inputs": {0: "batch_size"},
                  "outputs": {0: "batch_size"}},
    external_data=False)