import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .callbacks import ErrorCounter, RetryLogCollector
from .config import ScoringConfig
from .graph import build_graph, tool_trace
from .llm import get_llm, provider_and_model
from .schema import Lead, LeadScore

RESULT_FIELDS = ["lead_id", "category", "score", "confidence", "needs_review", "reason"]


def load_leads(path: str | Path) -> list[Lead]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Lead(**row) for row in csv.DictReader(f)]


def write_results(results: list[LeadScore], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for r in sorted(results, key=lambda r: (-r.score, -r.confidence)):
            writer.writerow({k: getattr(r, k) for k in RESULT_FIELDS})


def run(leads: list[Lead], config: ScoringConfig, output_dir: str | Path) -> list[LeadScore]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    graph = build_graph(get_llm(), config)
    provider, model = provider_and_model()

    results: list[LeadScore] = []
    log_path = output_dir / "decisions.jsonl"
    try:
        with log_path.open("a", encoding="utf-8") as log:
            for lead in leads:
                error_counter = ErrorCounter()  # new counter for every lead
                started = time.perf_counter()
                state: dict = {}
                with RetryLogCollector() as retries:  # catches SDK retry messages for this lead only
                    try:
                        state = graph.invoke(
                            {"lead": lead},
                            config={"recursion_limit": 25, "callbacks": [error_counter]},
                        )
                        result: LeadScore = state["result"]
                    except Exception as exc:
                        # Last line of defence: one broken lead must not stop the whole run.
                        result = LeadScore(
                            lead_id=lead.id,
                            category="unclassified",
                            score=1,
                            reason="Unexpected error while scoring; needs manual review.",
                            confidence=0.0,
                            needs_review=True,
                        )
                        error_counter.errors.append(f"pipeline: {type(exc).__name__}: {exc}"[:300])
                results.append(result)
                log.write(json.dumps({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "lead_id": lead.id,
                    "provider": provider,
                    "model": model,
                    "tools_called": tool_trace(state.get("messages", [])),
                    "attempts": state.get("attempts", 0),
                    "errors": state.get("errors", []),
                    "retries": retries.messages,
                    "llm_errors": error_counter.errors,
                    "result": result.model_dump(),
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                }, ensure_ascii=False) + "\n")
                log.flush()  # keep the log on disk even if the process is killed
                flag = " [REVIEW]" if result.needs_review else ""
                print(f"{lead.id}: {result.category:<20} score={result.score} conf={result.confidence:.2f}{flag}")
    finally:
        # Written even if the run is interrupted (Ctrl+C), so finished leads are never lost.
        write_results(results, output_dir / "results.csv")
    return results
