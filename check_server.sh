# 모델 상태 확인
curl http://localhost:8000/v2/models/ensemble/ready

# 모델 목록 조회
curl http://localhost:8000/v2/models

# 텍스트 생성 테스트
curl -X POST http://localhost:8000/v2/models/ensemble/infer \
  -H "Content-Type: application/json" \
  -d '{
    "inputs": [
      {"name": "text_input",  "shape": [1,1], "datatype": "BYTES",
       "data": ["안녕하세요, TensorRT-LLM입니다."]},
      {"name": "max_tokens",  "shape": [1,1], "datatype": "INT32",
       "data": [[200]]}
    ]
  }'
