import triton_python_backend_utils as pb_utils
import numpy as np

class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            img = pb_utils.get_input_tensor_by_name(request, "image")

            # ResNet-50 호출
            resnet_req = pb_utils.InferenceRequest(
                model_name="resnet50",
                requested_output_names=["output"],
                inputs=[img],
            )
            resnet_resp = resnet_req.exec(decoupled=False)
            feature = pb_utils.get_output_tensor_by_name(resnet_resp, "output")

            # 신뢰도가 낮으면 BERT 추가 분류
            score = feature.as_numpy().max()
            if score < 0.7:
                bert_req = pb_utils.InferenceRequest(
                    model_name="bert_classifier",
                    requested_output_names=["logits"],
                    inputs=[feature],
                )
                bert_resp = bert_req.exec(decoupled=False)
                logits = pb_utils.get_output_tensor_by_name(bert_resp, "logits")
            else:
                logits = feature  # 신뢰도 높으면 ResNet 출력 그대로

            responses.append(
                pb_utils.InferenceResponse(output_tensors=[logits])
            )
        return responses
