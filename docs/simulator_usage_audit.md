# Simulator usage audit

Scope: `trial_simulator`, schema version 1. This describes source-code instrumentation,
not verification of the deployed Cloud Run revision. Audit and Edit are unchanged.

## Delivery and common fields

The Simulator writes one structured JSON line to stdout per observed event, using
its existing `audit_log` callback (including the shared pitch page). Filter Cloud
Logging by service `clintrial-simulator` and `app = ctpredict`.

Every event preserves existing fields and adds:

| Field | Type | Meaning |
| --- | --- | --- |
| `app_variant` | string | `trial_simulator` |
| `audit_schema_version` | integer | `1` |
| `event_id` | string | UUID for this emitted event |
| `event_sequence` | integer | Increasing within the Streamlit session; gaps are possible |
| `visitor_id` | string | Existing salted network hash, or `unknown` |
| `session_id` | string | Existing Streamlit-session UUID |
| `simulation_mode` | boolean | Current mode |
| `selected_nct_id` | string/null | Current selection, retained for compatibility |

Use Cloud Logging's timestamp for wall-clock chronology; the sequence disambiguates
order within a session. There is no durable delivery queue. Serialization/stdout
failures are swallowed and may lose events. Logging makes no network requests.

## Events

| Event | Trigger and payload | Status |
| --- | --- | --- |
| `app_access` | Once per session | Existing |
| `landing_page_shown` | First introduction display in the session | Existing |
| `landing_demo_click` | Explicit Access Demo click; `source`, `seconds_on_landing` | Existing |
| `landing_page_view` | Existing transition to the application's landing/search view; not synonymous with pitch display | Existing |
| `search_trials` | Explicit search; existing sponsor, therapeutic area, phase, year, NCT and configuration filters | Existing |
| `open_trial` | Enter a different selected trial; trial metadata | Existing |
| `prediction_requested` | Explicit baseline score request; trial metadata | Existing |
| `prediction_success` | Baseline score available or edited model prediction successful; `score`, trial metadata | Existing |
| `simulation_mode_toggle` | Mode toggled; `toggle_state`, trial metadata | Existing |
| `simulation_prediction_requested` | Explicit Review Scenario action accepted with pending changes; metadata and fields below | Enriched |
| `trial_section_selected` | Existing score-view radio callback only; fields below | New, partial section coverage |
| `scenario_review_ready` | Visible review finalization returns a valid successful non-hidden scored trace | New |
| `scenario_review_failed` | Prediction error prevents the requested review, or visible review finalization is unsuccessful | New |

Existing prediction error events are unchanged: `prediction_api_error`,
`prediction_timeout`, `prediction_request_exception`, `prediction_invalid_response`,
`prediction_unexpected_error`, and `prediction_prerecorded_unavailable`.
The new review failure event is an outcome of the correlated experiment; do not
sum it with legacy errors as though they were separate failed experiments.

Trial metadata retains `nct_id`, `trial_label`, `sponsor`, `therapeutic_area`, `phase`,
and `start_year`. These describe the selected registry trial, not modified scenario
values. Existing `prediction_success.score` is not the final AI-reviewed Trial Score.

### Review request fields

- `review_request_id`: string UUID created for each explicit accepted click.
- `iteration_number`: null at request time; no parallel analytics iteration counter.
- `changed_structured_fields`, `changed_operational_fields`,
  `changed_description_fields`: sorted, unique arrays of canonical field-name strings.
- `changed_fields`: sorted union of those arrays.
- `changed_field_count`: integer union size.

Names come directly from the application's pending-change helpers and their existing
reference snapshots. They describe net pending changes at submission, not every edit
or keystroke. A reverted change disappears. Retrying review for an already-submitted
scenario can have empty arrays. Changes never submitted are not logged.
Only field names are added: no participant text, before/after values, prompts,
narratives, or full input payloads.

### Review outcome fields

Both outcomes contain `nct_id`, `review_request_id`, `iteration_number` (integer/null),
`elapsed_processing_seconds` (number), `outcome` (`ready`/`failed`), `cache_hit`
(boolean), and `reused_review` (boolean). Iteration comes from the existing snapshot,
falling back to the trace. Cache/reuse flags reflect available workflow metadata;
false can mean no matching flag was provided, not proof of a fresh provider call.

Outcomes also contain `participant_narrative_status` (bounded string: `valid`,
`invalid`, `unavailable`, or `unknown`), `narrative_warning_present` (boolean), and
`degraded_result` (boolean). A score-ready result is degraded when the narrative is
explicitly invalid/unavailable or a narrative warning exists. It remains a single
`scenario_review_ready` event, not a second failure event. The warning text is never
copied to usage logs. Missing/unrecognized status becomes `unknown`; without a warning,
that alone does not establish degradation or narrative success. Reports should distinguish
fully valid narratives, known degraded results, and unknown narrative status.

Failures add `failure_stage` (`prediction`/`review`) and bounded `reason_code`
(`prediction_unavailable`/`review_unavailable`). Raw exception/provider messages
are not included. Existing participant error behavior is preserved.

Elapsed time uses a monotonic clock from click to finalization, including processing
and intervening reruns. It is not active engagement time or provider-only latency.

`ready` means the existing workflow accepted a valid review for presentation. It does
**not** establish that the active browser tab displayed it or that the visitor read it.
There is deliberately no `scenario_review_displayed` event claiming that certainty.

### Section selection fields and limitations

`trial_section_selected` carries `nct_id`, `section_id = trial_score`,
`score_view_id` (`completion_outlook`/`reality_check`/`trial_score`), and
`selection_source = user`. It fires only from the existing radio's change callback.
Default/programmatic selections do not fire events. Clicking the already selected
option does not count as a new selection.

Pinned and inspected Streamlit version: 1.56.0. Main `st.tabs` controls currently use
the default `on_change="ignore"`; all tab bodies can execute even when inactive.
Adding callbacks would introduce new server reruns on tab changes. To preserve this
behavior, this implementation does not instrument main-tab clicks. Trial Information,
Population Details, and Trial Features selection remain unobservable. No render call
is used as a proxy for user selection. No controls, JavaScript, or dependencies change.

## Lifecycle and interpretation

One active audit request is held per Streamlit session. Terminal finalization consumes
it before output; reruns cannot emit both success and failure or repeat its outcome.
Hidden-baseline reviews and internal retries do not create experiments. Cached and
reused visible results can complete the explicit request. Trial/mode resets clear the
request, and outcomes for a different trial cannot attach to it. A new explicit request
replaces any unfinished one. Storage does not grow with the number of experiments.

Disconnects, restarts, navigation, overwritten requests, or telemetry loss can leave
requests without outcomes. Do not classify these as confirmed failures or abandonment.
Direct links can bypass introduction and search; funnels are not mandatory linear paths.

Visitor IDs approximate public networks, not identified people: shared networks may
merge people, network changes may split one person, and missing addresses collapse
under `unknown`. Own-network exclusions require matching IP/salt behavior. Sessions
are Streamlit sessions, not guaranteed unique visits or people across browser tabs.
Introduction elapsed time is available only for Access Demo clicks, includes idle time,
and starts at the first introduction display in that session.

These events support engagement funnels, topic/field interest summaries, and ordered
session journeys, with the section/presentation limitations above. No SQL is included.

## Verification and post-deployment checklist

Local checks: `python scripts/check_simulator_usage_audit.py` exercises the helper and
actual view hooks with fixture state, including failures, reruns, correlation, pending
field groups, and finalization. Existing narrative snapshot/visual checks cover adjacent
contracts. These are not live browser or provider verification.

After a separately authorized Simulator deployment:

1. Confirm the Cloud Run service uses the new revision and emits schema-1 JSON events.
2. In a fresh session, open introduction, enter demo, search, open a trial, request its
   baseline score, and select a score subview. Check visitor/session and event order.
3. Submit structured, operational-only, and description-only changes. Confirm field
   names (without values/text), one request ID per click, and one correlated outcome.
4. Repeat with another iteration and a cached/reused result; inspect iteration and flags.
5. Verify a controlled review failure in an appropriate test environment retains normal
   UI error behavior and emits a bounded failure outcome. Do not disrupt public service.
6. Navigate between trials and modes; confirm no old-request outcomes attach to new trials.
7. Confirm main tab navigation and Audit/Edit still behave as before. Review Console
   records before treating local event contracts as verified production analytics.
