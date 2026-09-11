"""Best-effort, session-local usage events; no application state decisions."""
import json
import time
import uuid
from functools import wraps

REQUEST_KEY = "_usage_review_request"


def best_effort(function):
    @wraps(function)
    def guarded(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception:
            # Usage telemetry must never interrupt the participant workflow.
            return None
    return guarded


@best_effort
def emit(state, payload, writer=None):
    sequence = int(state.get("_usage_event_sequence", 0)) + 1
    state["_usage_event_sequence"] = sequence
    record = {
        **payload,
        "app_variant": "trial_simulator",
        "audit_schema_version": 1,
        "event_id": str(uuid.uuid4()),
        "event_sequence": sequence,
    }
    line = json.dumps(record, default=str, allow_nan=False)
    if writer is None:
        print(line, flush=True)
    else:
        writer(line)


@best_effort
def clear_request(state):
    state.pop(REQUEST_KEY, None)


@best_effort
def begin_review(state, log, trial_fields, *, structured, operational, description):
    groups = {
        "changed_structured_fields": sorted(set(structured)),
        "changed_operational_fields": sorted(set(operational)),
        "changed_description_fields": sorted(set(description)),
    }
    changed = sorted(set().union(*groups.values()))
    request = {
        "review_request_id": str(uuid.uuid4()),
        "nct_id": str(trial_fields.get("nct_id") or ""),
        "started": time.monotonic(),
    }
    state[REQUEST_KEY] = request
    log(
        "simulation_prediction_requested",
        **trial_fields,
        review_request_id=request["review_request_id"],
        iteration_number=None,
        changed_fields=changed,
        changed_field_count=len(changed),
        **groups,
    )


@best_effort
def finish_review(state, log, nct_id, *, ready=False, trace=None, snapshot=None,
                  failure_stage="review", reason_code="review_unavailable"):
    request = state.get(REQUEST_KEY)
    if not request or request["nct_id"] != str(nct_id or ""):
        return
    trace = trace or {}
    snapshot = snapshot or {}
    if trace.get("hidden_baseline") or snapshot.get("source") == "prerecorded_baseline":
        return
    # Consume before output: reruns and output failures cannot duplicate outcomes.
    state.pop(REQUEST_KEY, None)
    iteration = (snapshot.get("iteration_context") or {}).get("iteration_number")
    if iteration is None:
        iteration = trace.get("iteration_id")
    try:
        iteration = int(iteration) if iteration is not None else None
    except (TypeError, ValueError, OverflowError):
        iteration = None
    metadata = trace.get("workflow_metadata") or {}
    narrative_status = trace.get("participant_narrative_status")
    if narrative_status not in {"valid", "invalid", "unavailable"}:
        narrative_status = "unknown"
    narrative_warning = bool(trace.get("participant_narrative_warning"))
    fields = {
        "participant_narrative_status": narrative_status,
        "degraded_result": bool(ready and (
            narrative_status in {"invalid", "unavailable"} or narrative_warning
        )),
        "narrative_warning_present": narrative_warning,
        "nct_id": request["nct_id"],
        "review_request_id": request["review_request_id"],
        "iteration_number": iteration,
        "elapsed_processing_seconds": round(max(0, time.monotonic() - request["started"]), 3),
        "outcome": "ready" if ready else "failed",
        "cache_hit": bool(trace.get("cached") or metadata.get("session_cache_hit")
                          or metadata.get("review_store_cache_hit")),
        "reused_review": bool(trace.get("status") == "reused_previous_review"
                             or metadata.get("same_state_participant_narrative_reused")
                             or metadata.get("same_state_score_reuse")),
    }
    if not ready:
        fields.update(
            failure_stage=failure_stage if failure_stage in {"prediction", "review"} else "review",
            reason_code=reason_code if reason_code in {
                "prediction_unavailable", "review_unavailable"
            } else "review_unavailable",
        )
    log("scenario_review_ready" if ready else "scenario_review_failed", **fields)
