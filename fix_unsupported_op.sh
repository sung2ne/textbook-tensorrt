pip install onnxsim onnx

# onnx-simplifier로 불필요한 노드 제거
python -m onnxsim model.onnx model_simplified.onnx

# INT64 → INT32 캐스팅 시도
python -c "
import onnx
from onnx import numpy_helper
import numpy as np

model = onnx.load('model.onnx')
for init in model.graph.initializer:
    if init.data_type == onnx.TensorProto.INT64:
        arr = numpy_helper.to_array(init).astype(np.int32)
        init.CopyFrom(numpy_helper.from_array(arr, init.name))
        init.data_type = onnx.TensorProto.INT32
onnx.save(model, 'model_int32.onnx')
"
