import asyncio
import tritonclient.http.aio as async_httpclient
import numpy as np

async def infer_one(client, idx: int) -> int:
    img = np.random.randn(1, 3, 224, 224).astype(np.float32)
    inputs = [async_httpclient.InferInput("input", img.shape, "FP32")]
    inputs[0].set_data_from_numpy(img)

    result = await client.infer("resnet50", inputs)
    return result.as_numpy("output").argmax()

async def main():
    async with async_httpclient.InferenceServerClient("localhost:8000") as client:
        tasks = [infer_one(client, i) for i in range(50)]
        results = await asyncio.gather(*tasks)
    print(f"결과 {len(results)}개: {results[:5]}...")

asyncio.run(main())
