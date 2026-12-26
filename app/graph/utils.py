"""
Utility helpers for tracing, timing, and logging LangGraph node executions.
"""

import json
from pathlib import Path
import time
from typing import Any, Callable
from loguru import logger
from amocpd.app.graph.state import NodeEvent
from amocpd.app.config import settings


def log_node_event(event: NodeEvent) -> None:
    """Log node event to loguru logger and append to JSONL trace file."""
    # Console/file structured log
    logger.info(
        f"[{event.node_name}] completed in {event.latency_ms:.2f}ms | status: {event.status} | summary: {event.output_summary}"
    )

    # Append to trace JSONL file
    try:
        trace_file = Path(settings.logging.trace_jsonl_file)
        trace_file.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "node_name": event.node_name,
            "timestamp": event.timestamp.isoformat(),
            "latency_ms": event.latency_ms,
            "status": event.status,
            "input_summary": event.input_summary,
            "output_summary": event.output_summary,
            "details": event.details,
        }
        with open(trace_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        logger.warning(f"Could not write trace JSONL: {e}")


def timed_node(node_name: str) -> Callable:
    """Decorator to wrap a LangGraph node function with timing, logging, and event creation."""

    def decorator(fn: Callable) -> Callable:
        def wrapper(state: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
            start_time = time.perf_counter()
            input_preview = str(state.get("user_input", ""))[:120]
            try:
                result = fn(state, *args, **kwargs)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                
                output_preview = ""
                if "response" in result and result["response"]:
                    output_preview = str(result["response"])[:120]
                elif "poisoning_verdict" in result and result["poisoning_verdict"]:
                    output_preview = f"Verdict: {result['poisoning_verdict'].label} (score: {result['poisoning_verdict'].score:.2f})"
                elif "candidate_memory" in result and result["candidate_memory"]:
                    output_preview = f"Candidate: {result['candidate_memory'].text[:60]}"
                else:
                    output_preview = f"Keys updated: {list(result.keys())}"

                event = NodeEvent(
                    node_name=node_name,
                    latency_ms=round(elapsed_ms, 2),
                    status="success",
                    input_summary=input_preview,
                    output_summary=output_preview,
                    details={"result_keys": list(result.keys())},
                )
                log_node_event(event)

                # Ensure trace is appended
                existing_trace = list(state.get("trace", []))
                existing_trace.append(event)
                result["trace"] = existing_trace
                return result

            except Exception as e:
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0
                logger.error(f"Node '{node_name}' failed after {elapsed_ms:.2f}ms: {e}")
                event = NodeEvent(
                    node_name=node_name,
                    latency_ms=round(elapsed_ms, 2),
                    status="error",
                    input_summary=input_preview,
                    output_summary=f"ERROR: {str(e)}",
                    details={"error": str(e)},
                )
                log_node_event(event)
                raise

        return wrapper

    return decorator
