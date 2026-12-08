"""Analysis telemetry without document text, generated answers, or credentials."""
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

_TRACER = trace.get_tracer('graph_rag.graph.document_analysis')


@contextmanager
def analysis_span(name, **attributes):
    with _TRACER.start_as_current_span(name, attributes=attributes,
                                       record_exception=False, set_status_on_exception=False) as span:
        try:
            yield span
        except BaseException as exc:
            # Provider/Pydantic exception strings can contain source text or model output.
            span.set_attribute('error.type', type(exc).__name__)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise
