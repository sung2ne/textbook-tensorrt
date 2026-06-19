import torch
from transformers import BertModel

model = BertModel.from_pretrained("bert-base-uncased").eval()

batch, seq = 1, 128
input_ids = torch.zeros(batch, seq, dtype=torch.long)
attention_mask = torch.ones(batch, seq, dtype=torch.long)

torch.onnx.export(
    model, (input_ids, attention_mask),
    "bert_base.onnx",
    opset_version=17,
    input_names=["input_ids", "attention_mask"],
    output_names=["last_hidden_state", "pooler_output"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "last_hidden_state": {0: "batch", 1: "seq"},
        "pooler_output": {0: "batch"},
    },
)
