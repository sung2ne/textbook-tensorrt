from opentelemetry import trace, metrics
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor

# 트레이서 설정
provider = TracerProvider()
provider.add_span_processor(
    BatchSpanProcessor(OTLPSpanExporter(endpoint="http://otel-collector:4317"))
)
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("trt.inference")

# 메트릭 설정
meter_provider = MeterProvider()
metrics.set_meter_provider(meter_provider)
meter = metrics.get_meter("trt.inference")


# GenAI 시맨틱 컨벤션 메트릭 정의
token_usage = meter.create_histogram(
    name="gen_ai.client.token.usage",
    unit="token",
    description="LLM 요청당 토큰 사용량",
)

operation_duration = meter.create_histogram(
    name="gen_ai.client.operation.duration",
    unit="s",
    description="GenAI 연산 소요 시간",
)

def trace_llm_inference(func):
    """LLM 추론 함수를 OpenTelemetry 스팬으로 감싸는 데코레이터."""
    def wrapper(prompt: str, max_tokens: int = 512, **kwargs):
        with tracer.start_as_current_span("gen_ai.chat") as span:
            # GenAI 시맨틱 컨벤션 속성
            span.set_attribute("gen_ai.system", "tensorrt-llm")
            span.set_attribute("gen_ai.request.model", "llama-3-8b")
            span.set_attribute("gen_ai.request.max_tokens", max_tokens)

            import time
            t0 = time.perf_counter()
            result = func(prompt, max_tokens=max_tokens, **kwargs)
            elapsed = time.perf_counter() - t0

            # 결과 메트릭 기록
            input_tokens = len(prompt.split())       # 실제로는 토크나이저 사용
            output_tokens = len(result.split())

            span.set_attribute("gen_ai.usage.input_tokens", input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", output_tokens)
            span.set_attribute("gen_ai.response.finish_reason", "stop")

            token_usage.record(
                input_tokens,
                {"gen_ai.token.type": "input", "gen_ai.request.model": "llama-3-8b"}
            )
            token_usage.record(
                output_tokens,
                {"gen_ai.token.type": "output", "gen_ai.request.model": "llama-3-8b"}
            )
            operation_duration.record(
                elapsed,
                {"gen_ai.system": "tensorrt-llm"}
            )
            return result
    return wrapper
