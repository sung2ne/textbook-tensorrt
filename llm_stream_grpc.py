import tritonclient.grpc as grpcclient
import numpy as np
import queue as queue_module

client = grpcclient.InferenceServerClient(url="localhost:8001")
token_queue = queue_module.Queue()

def stream_callback(result, error):
    if error:
        token_queue.put(error)
    else:
        output = result.as_numpy("text_output")
        if output is not None:
            token = output[0].decode("utf-8")
            token_queue.put(token)
        # 생성 완료 시 None 삽입
        if result.get_response().parameters.get("triton_final_response", {}).bool_param:
            token_queue.put(None)

prompt = "TensorRT-LLM의 In-flight Batching을 설명해줘."
inputs = [
    grpcclient.InferInput("text_input", [1, 1], "BYTES"),
    grpcclient.InferInput("max_tokens", [1, 1], "INT32"),
    grpcclient.InferInput("streaming", [1, 1], "BOOL"),
]
inputs[0].set_data_from_numpy(np.array([[prompt.encode()]]))
inputs[1].set_data_from_numpy(np.array([[512]], dtype=np.int32))
inputs[2].set_data_from_numpy(np.array([[True]]))

client.start_stream(callback=stream_callback)
client.async_stream_infer("ensemble", inputs)

# 토큰 수신 루프
print("생성:", end=" ", flush=True)
while True:
    token = token_queue.get()
    if token is None:
        break
    if isinstance(token, Exception):
        print(f"\n오류: {token}")
        break
    print(token, end="", flush=True)

client.stop_stream()
print()
