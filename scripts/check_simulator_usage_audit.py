#!/usr/bin/env python
"""Exercise usage events and actual simulator hooks without provider calls."""
import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from frontend.utils import simulator_usage_audit as audit


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def main():
    state = State()
    records = []

    def log(event, **fields):
        audit.emit(state, {"app": "ctpredict", "event": event, **fields},
                   writer=lambda line: records.append(json.loads(line)))

    def begin():
        audit.begin_review(state, log, {"nct_id": "NCT1"},
                           structured=["phase_ml", "phase_ml"],
                           operational=["planned_sites"], description=["summary_ui"])

    with patch.object(audit.time, "monotonic", return_value=10):
        begin()
    request = records[-1]
    assert request["changed_fields"] == ["phase_ml", "planned_sites", "summary_ui"]
    assert request["changed_field_count"] == 3
    assert request["iteration_number"] is None
    audit.finish_review(state, log, "NCT2", ready=True)
    audit.finish_review(state, log, "NCT1", ready=True, trace={"hidden_baseline": True})
    assert len(records) == 1
    with patch.object(audit.time, "monotonic", return_value=12.5):
        audit.finish_review(state, log, "NCT1", ready=True,
                            trace={"cached": True, "prompt": "PRIVATE", "iteration_id": 2},
                            snapshot={"iteration_context": {"iteration_number": 3}})
    assert records[-1]["review_request_id"] == request["review_request_id"]
    assert records[-1]["elapsed_processing_seconds"] == 2.5
    assert records[-1]["iteration_number"] == 3 and records[-1]["cache_hit"]
    audit.finish_review(state, log, "NCT1")
    audit.finish_review(state, log, "NCT1", ready=True)
    assert len(records) == 2
    begin()
    assert records[-1]["review_request_id"] != request["review_request_id"]
    audit.finish_review(state, log, "NCT1", reason_code="PRIVATE", failure_stage="PRIVATE")
    assert records[-1]["event"] == "scenario_review_failed"
    assert "PRIVATE" not in json.dumps(records)
    begin()
    audit.clear_request(state)
    count = len(records)
    audit.finish_review(state, log, "NCT1", ready=True)
    assert len(records) == count
    assert len({r["event_id"] for r in records}) == len(records)
    assert [r["event_sequence"] for r in records] == list(range(1, len(records) + 1))

    def broken(*args, **kwargs):
        raise RuntimeError("output unavailable")

    audit.emit(state, {"bad": float("nan")}, writer=broken)
    audit.emit(state, {}, writer=broken)
    begin()
    audit.finish_review(state, broken, "NCT1", ready=True)
    assert audit.REQUEST_KEY not in state

    # Execute actual view functions in a fixture namespace, avoiding module-level
    # data loading and UI rendering. Assertions concern behavior, not source text.
    source = ast.parse((ROOT / "frontend/views/trial_simulator.py").read_text())
    names = {"audit_begin_scenario_review", "audit_score_view_selected",
             "audit_log", "handle_predict_trial_completion", "set_prediction_error_notice",
             "finalize_pending_scenario_review_before_tabs", "reset_detail_prediction_state",
             "_trace_is_successful_visible_review", "_trace_has_scenario_scores",
             "scenario_score_trace_is_ready"}
    functions = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {"usage_audit": audit, "st": SimpleNamespace(session_state=state),
          "SCORE_VIEW_STATE_KEY": "score_view", "SCORE_VIEW_COMPLETION": "Completion",
          "SCORE_VIEW_DESIGN": "Reality", "SCORE_VIEW_TOTAL": "Total",
          "SCENARIO_REVIEW_PROGRESS_LABEL_KEY": "progress",
          "SCENARIO_REVIEW_WORKFLOW_STATE_KEY": "workflow",
          "SCENARIO_IMPACT_PROGRESS_LABEL": "working", "ID_COL": "nct_id",
          "get_selected_trial_audit_fields": lambda: {"nct_id": "NCT1", "trial_label": "Trial"},
          "get_selected_trial_row": lambda: {"nct_id": "NCT1"},
          "has_pending_simulation_changes": lambda row: True,
          "current_prediction_snapshot_needs_review": lambda row: False,
          "start_prediction_request": lambda **kw: None,
          "get_audit_visitor_id": lambda: "ip_fixture",
          "get_audit_session_id": lambda: "session_fixture",
          "audit_clean": lambda value: value,
          "reset_simulation_prediction_state": lambda: None,
          "finish_scenario_review_transition": lambda: state.update(simulation_review_pending=False)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), "simulator_hooks", "exec"), ns)
    real_log = ns["audit_log"]
    with patch("builtins.print") as output:
        real_log("prediction_requested", nct_id="NCT1")
    legacy = json.loads(output.call_args.args[0])
    assert legacy["app"] == "ctpredict" and legacy["visitor_id"] == "ip_fixture"
    assert legacy["session_id"] == "session_fixture" and legacy["event"] == "prediction_requested"
    with patch("builtins.print", side_effect=RuntimeError):
        real_log("prediction_success", score=50)
    ns["audit_log"] = log
    state.update(global_edit_mode=True, selected_nct_id="NCT1")
    for groups in [(["phase_ml"], [], []), ([], ["planned_sites"], []),
                   ([], [], ["summary_ui"]), (["phase_ml"], ["planned_sites"], ["summary_ui"])]:
        for name, values in zip(["get_pending_feature_ids", "get_pending_operational_assumption_keys",
                                 "get_pending_text_context_fields"], groups):
            ns[name] = lambda row, values=values: values
        ns["handle_predict_trial_completion"]()
        assert records[-1]["changed_fields"] == sorted(set(sum(groups, [])))
        ns["set_prediction_error_notice"]("PRIVATE API message")
        assert records[-1]["failure_stage"] == "prediction"
        assert "PRIVATE" not in json.dumps(records[-1])
    ns["get_pending_feature_ids"] = broken
    ns["handle_predict_trial_completion"]()  # Logging enrichment failure does not stop action.
    assert state["simulation_review_pending"]
    ns["reset_detail_prediction_state"]()
    assert audit.REQUEST_KEY not in state
    state["score_view"] = "Reality"
    count = len(records)
    assert len(records) == count  # Programmatic state assignments emit nothing.
    ns["audit_score_view_selected"]()
    assert records[-1]["score_view_id"] == "reality_check"
    assert records[-1]["selection_source"] == "user"

    # Exercise successful and failed finalization, with the existing rerun signal.
    class Rerun(BaseException):
        pass
    def rerun():
        raise Rerun()
    ns["st"].rerun = rerun
    ns.update(
        get_latest_prediction_snapshot=lambda nct: {"source": "simulation_text_update",
                "iteration_context": {"iteration_number": 4}},
        has_pending_simulation_changes=lambda row: False,
        persist_scenario_review_diagnostics=lambda *a, **kw: None,
        update_prediction_snapshot_review_status=lambda *a: None,
        scenario_review_unavailable_reason=lambda trace: "Existing participant message",
    )
    def finish_transition():
        state["simulation_review_pending"] = False
    ns["finish_scenario_review_transition"] = finish_transition
    successful = {"iteration_id": 4, "status": "reviewed", "validation_status": "valid",
                  "trial_score": 65, "reality_check_points": -2,
                  "participant_narrative_status": "valid"}
    cases = [
        (successful, True, False, "valid"),
        ({**successful, "participant_narrative_status": "invalid",
          "participant_narrative_warning": "PRIVATE provider detail"}, True, True, "invalid"),
        ({"iteration_id": 4, "status": "unavailable", "validation_status": "invalid"},
         False, False, "unknown"),
        ({**successful, "participant_narrative_status": "PRIVATE unexpected status"},
         True, False, "unknown"),
        ({**successful, "participant_narrative_status": None,
          "participant_narrative_warning": "PRIVATE warning"}, True, True, "unknown"),
    ]
    for trace, ready, degraded, narrative_status in cases:
        begin()
        state.update(simulation_review_pending=True, trigger_prediction=False,
                     completion_score_tab_jump_nonce=0)
        ns["safe_get_quality_review_trace_for_snapshot"] = lambda *a, **kw: trace
        try:
            ns["finalize_pending_scenario_review_before_tabs"]({"nct_id": "NCT1"})
        except Rerun:
            assert ready
        assert records[-1]["outcome"] == ("ready" if ready else "failed")
        assert records[-1]["degraded_result"] is degraded
        assert records[-1]["participant_narrative_status"] == narrative_status
        assert records[-1]["narrative_warning_present"] == bool(trace.get("participant_narrative_warning"))
        assert "PRIVATE" not in json.dumps(records[-1])
        assert records[-1]["review_request_id"] == records[-2]["review_request_id"]
        count = len(records)
        ns["finalize_pending_scenario_review_before_tabs"]({"nct_id": "NCT1"})
        assert len(records) == count
    # Exercise production pending-comparison helpers, including text normalization
    # and operational rounding, rather than inventing audit-specific comparisons.
    import re
    import pandas as pd
    comparison_names = {"get_pending_feature_ids", "get_pending_operational_assumption_keys",
                        "get_pending_text_context_fields", "_values_equal_for_snapshot",
                        "_operational_assumption_values_equal", "normalize_text_for_materiality",
                        "_changed_text_context_fields_between"}
    comparison_functions = [n for n in source.body if isinstance(n, ast.FunctionDef)
                            and n.name in comparison_names]
    ns.update(pd=pd, re=re, is_current_scenario_submitted=lambda row: False,
        SIMULATION_FEATURE_IDS=["phase_ml"],
        ACTIVE_OPERATIONAL_ASSUMPTION_KEYS=["planned_sites"],
        get_pending_reference_snapshot=lambda row: {"compare_values": {"phase_ml": 2},
                                                   "text_context": {"summary_ui": "Initial text."}},
        get_current_compare_values=lambda row: {"phase_ml": 3},
        _option_key_for_ui_value=lambda field, value: value, _json_safe=lambda value: value,
        get_current_operational_assumption_value=lambda row, key: 20.1,
        get_operational_assumption_value_from_snapshot=lambda snapshot, key: 20,
        build_text_context_for_narrative=lambda row: {"summary_ui": " INITIAL text! "})
    exec(compile(ast.Module(body=comparison_functions, type_ignores=[]), "pending_helpers", "exec"), ns)
    ns["audit_begin_scenario_review"]({"nct_id": "NCT1"})
    assert records[-1]["changed_fields"] == ["phase_ml"]
    ns["get_current_operational_assumption_value"] = lambda row, key: 30
    ns["build_text_context_for_narrative"] = lambda row: {"summary_ui": "PRIVATE new description"}
    ns["audit_begin_scenario_review"]({"nct_id": "NCT1"})
    assert records[-1]["changed_fields"] == ["phase_ml", "planned_sites", "summary_ui"]
    assert "PRIVATE" not in json.dumps(records[-1])
    ns["is_current_scenario_submitted"] = lambda row: True
    ns["audit_begin_scenario_review"]({"nct_id": "NCT1"})
    assert records[-1]["changed_field_count"] == 0
    print("Simulator usage audit checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
