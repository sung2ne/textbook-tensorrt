import triton_python_backend_utils as pb_utils
import numpy as np
from transformers import AutoTokenizer

class TritonPythonModel:
    def initialize(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained(
            "/engines/llama3-8b-tokenizer"
        )
        self.tokenizer.padding_side = "left"

    def execute(self, requests):
        responses = []
        for request in requests:
            query = pb_utils.get_input_tensor_by_name(request, "QUERY")
            query_str = query.as_numpy()[0].decode("utf-8")

            tokens = self.tokenizer(
                query_str, return_tensors="np", padding=False
            )
            input_ids = tokens["input_ids"].astype(np.int32)
            input_lengths = np.array([[input_ids.shape[1]]], dtype=np.int32)

            out_ids = pb_utils.Tensor("input_ids", input_ids)
            out_len = pb_utils.Tensor("input_lengths", input_lengths)
            responses.append(
                pb_utils.InferenceResponse(output_tensors=[out_ids, out_len])
            )
        return responses
