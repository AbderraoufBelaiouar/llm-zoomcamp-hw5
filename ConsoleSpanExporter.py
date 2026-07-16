from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from rag_helper import RAGTraced
from starter import index, client
from exporter import SQLiteSpanExporter

provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(SQLiteSpanExporter("traces.db")))
trace.set_tracer_provider(provider)

tracer = trace.get_tracer("llm-zoomcamp")
assistant = RAGTraced(index=index, llm_client=client, tracer=tracer)

try:
    with tracer.start_as_current_span("my_operation") as span:
        answer = assistant.rag(
            "How does the agentic loop keep calling the model until it stops?"
        )
        print(answer)
        span.set_attribute("my_key", "my_value")
finally:
    # Ensure exporter connections are cleanly closed and spans flushed
    provider.shutdown()
