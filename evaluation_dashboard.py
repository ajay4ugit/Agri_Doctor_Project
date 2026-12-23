import unicodedata
from statistics import median
from typing import Any

import pandas as pd
import streamlit as st

from evaluation_store import EvaluationStoreError, load_runs, save_human_review
from guardrails import GuardrailViolation, validate_farmer_inputs


def _normalize_label(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(
        "".join(character if character.isalnum() else " " for character in normalized).split()
    )


def classification_metrics(runs: list[dict[str, Any]]) -> dict[str, float | int]:
    reviewed = [
        run
        for run in runs
        if isinstance(run.get("reference_diagnosis"), str)
        and run["reference_diagnosis"].strip()
        and isinstance(run.get("predicted_diagnosis"), str)
        and run["predicted_diagnosis"].strip()
    ]
    if not reviewed:
        return {
            "reviewed": 0,
            "accuracy": 0.0,
            "exact_match": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    pairs = [
        (
            _normalize_label(run["predicted_diagnosis"]),
            _normalize_label(run["reference_diagnosis"]),
        )
        for run in reviewed
    ]
    labels = {predicted for predicted, _ in pairs} | {
        expected for _, expected in pairs
    }
    macro_precision = []
    macro_recall = []
    macro_f1 = []
    for label in labels:
        true_positive = sum(
            predicted == label and expected == label for predicted, expected in pairs
        )
        false_positive = sum(
            predicted == label and expected != label for predicted, expected in pairs
        )
        false_negative = sum(
            predicted != label and expected == label for predicted, expected in pairs
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            (2 * precision * recall / (precision + recall))
            if precision + recall
            else 0.0
        )
        macro_precision.append(precision)
        macro_recall.append(recall)
        macro_f1.append(f1)

    accuracy = sum(predicted == expected for predicted, expected in pairs) / len(pairs)
    return {
        "reviewed": len(pairs),
        "accuracy": accuracy,
        "exact_match": accuracy,
        "precision": sum(macro_precision) / len(macro_precision),
        "recall": sum(macro_recall) / len(macro_recall),
        "f1": sum(macro_f1) / len(macro_f1),
    }


def _percent(numerator: int | float, denominator: int | float) -> str:
    return f"{100 * numerator / denominator:.1f}%" if denominator else "N/A"


def _median_latency(runs: list[dict[str, Any]], field: str) -> str:
    values = [
        float(run[field])
        for run in runs
        if isinstance(run.get(field), (int, float)) and run[field] >= 0
    ]
    return f"{median(values):.0f} ms" if values else "N/A"


def _reported_tokens(runs: list[dict[str, Any]], field: str) -> tuple[int, int]:
    values = [run[field] for run in runs if isinstance(run.get(field), int)]
    return sum(values), len(values)


def _label_for_run(run: dict[str, Any]) -> str:
    date = str(run["started_at"]).replace("T", " ")
    diagnosis = run.get("predicted_diagnosis") or "No validated diagnosis"
    return f"{date[:19]} — {diagnosis[:60]}"


def _render_review_form(runs: list[dict[str, Any]]) -> None:
    pending = [
        run
        for run in runs
        if run["status"] == "success"
        and not (run.get("reference_diagnosis") or "").strip()
    ]
    st.subheader("Human review")
    st.caption(
        "Add a verified reference diagnosis to calculate classification metrics. "
        "Review ratings are stored locally with the run metrics."
    )
    if not pending:
        st.info("No completed runs are waiting for human review.")
        return

    runs_by_id = {run["run_id"]: run for run in pending}
    with st.form("human_evaluation_form", clear_on_submit=True):
        run_id = st.selectbox(
            "Completed assessment",
            list(runs_by_id),
            format_func=lambda value: _label_for_run(runs_by_id[value]),
        )
        selected_run = runs_by_id[run_id]
        st.write(
            f"**Pathologist Agent assessment:** {selected_run['predicted_diagnosis']}"
        )
        reference = st.text_input(
            "Human-verified reference diagnosis",
            max_chars=80,
            help="Use a confirmed diagnosis from a qualified local expert or laboratory.",
        )
        helpful = st.selectbox(
            "Was the advisory useful?",
            ["Not rated", "Yes", "No"],
        )
        grounded = st.selectbox(
            "Was the advisory supported by the confirmed diagnosis?",
            ["Not rated", "Yes", "No"],
        )
        submitted = st.form_submit_button("Save human review", type="primary")

    if submitted:
        try:
            clean_reference, _ = validate_farmer_inputs(reference, "")
            if not clean_reference:
                raise GuardrailViolation("Enter a human-verified reference diagnosis.")
            save_human_review(
                run_id,
                reference_diagnosis=clean_reference,
                advisory_helpful=None if helpful == "Not rated" else helpful == "Yes",
                advisory_grounded=None if grounded == "Not rated" else grounded == "Yes",
            )
        except GuardrailViolation as exc:
            st.error(str(exc))
        except EvaluationStoreError as exc:
            st.error(str(exc))
        else:
            st.success("Human review saved.")
            st.rerun()


def _render_quality_metrics(runs: list[dict[str, Any]]) -> None:
    metrics = classification_metrics(runs)
    st.subheader("Human-reviewed diagnosis quality")
    if not metrics["reviewed"]:
        st.info(
            "Accuracy, precision, recall, F1, and exact match require a human-verified "
            "reference diagnosis. Add reviews below to populate these scores."
        )
    else:
        st.caption(
            f"Calculated from {metrics['reviewed']} manually reviewed diagnosis labels; "
            "these scores are only as reliable as the reference labels."
        )
        columns = st.columns(5)
        for column, label, key in zip(
            columns,
            ("Accuracy", "Macro precision", "Macro recall", "Macro F1", "Exact match"),
            ("accuracy", "precision", "recall", "f1", "exact_match"),
        ):
            column.metric(label, f"{100 * float(metrics[key]):.1f}%", border=True)

    reviewed_advisories = [
        run for run in runs if run.get("advisory_helpful") is not None
    ]
    grounded_advisories = [
        run for run in runs if run.get("advisory_grounded") is not None
    ]
    useful_count = sum(run["advisory_helpful"] == 1 for run in reviewed_advisories)
    grounded_count = sum(run["advisory_grounded"] == 1 for run in grounded_advisories)
    left, right = st.columns(2)
    left.metric(
        "Human advisory helpfulness",
        _percent(useful_count, len(reviewed_advisories)),
        help=f"{len(reviewed_advisories)} advisories rated",
        border=True,
    )
    right.metric(
        "Human advisory groundedness",
        _percent(grounded_count, len(grounded_advisories)),
        help=f"{len(grounded_advisories)} advisories rated",
        border=True,
    )


def _render_latency_chart(runs: list[dict[str, Any]]) -> None:
    chart_runs = [
        run
        for run in reversed(runs[-100:])
        if run["status"] in {"success", "failed"}
    ]
    if not chart_runs:
        return
    source = pd.DataFrame(
        [
            {
                "Run": str(index + 1),
                "Pathologist (ms)": run["pathologist_latency_ms"],
                "Extension officer (ms)": run["extension_latency_ms"],
                "End to end (ms)": run["total_latency_ms"],
            }
            for index, run in enumerate(chart_runs)
        ]
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis"},
            "legend": {},
            "dataset": {"source": source},
            "xAxis": {"type": "category", "name": "Run"},
            "yAxis": {"type": "value", "name": "Latency (ms)"},
            "series": [
                {
                    "name": label,
                    "type": "line",
                    "connectNulls": False,
                    "encode": {"x": "Run", "y": label},
                }
                for label in (
                    "Pathologist (ms)",
                    "Extension officer (ms)",
                    "End to end (ms)",
                )
            ],
        },
        height=320,
        alt="Agent response latency by assessment run",
        key="evaluation_latency_chart",
    )


def render_performance_dashboard() -> None:
    st.title("LLM performance dashboard")
    st.caption(
        "Operational metrics and human-reviewed evaluation for the Pathologist and "
        "Extension Officer agents. Prompts, images, API keys, and full responses are "
        "not stored in this dashboard."
    )
    try:
        runs = load_runs()
    except EvaluationStoreError as exc:
        st.error(str(exc))
        return

    terminal_runs = [run for run in runs if run["status"] in {"success", "failed"}]
    successes = [run for run in terminal_runs if run["status"] == "success"]
    failures = [run for run in terminal_runs if run["status"] == "failed"]
    running = sum(run["status"] == "running" for run in runs)

    with st.grid(3, gap="medium"):
        st.metric(
            "Task completion",
            _percent(len(successes), len(terminal_runs)),
            help=f"{len(successes)} successful of {len(terminal_runs)} completed runs",
            border=True,
        )
        st.metric(
            "Error rate",
            _percent(len(failures), len(terminal_runs)),
            help="Failed completed runs divided by completed runs",
            border=True,
        )
        st.metric("Runs in progress", str(running), border=True)
        st.metric(
            "Pathologist median latency",
            _median_latency(terminal_runs, "pathologist_latency_ms"),
            border=True,
        )
        st.metric(
            "Extension Officer median latency",
            _median_latency(terminal_runs, "extension_latency_ms"),
            border=True,
        )
        st.metric(
            "End-to-end median latency",
            _median_latency(terminal_runs, "total_latency_ms"),
            border=True,
        )

    pathologist_attempts = sum(run["pathologist_attempted"] for run in terminal_runs)
    extension_attempts = sum(run["extension_attempted"] for run in terminal_runs)
    valid_agents = sum(run["pathologist_success"] for run in terminal_runs) + sum(
        run["extension_success"] for run in terminal_runs
    )
    total_agent_attempts = pathologist_attempts + extension_attempts
    valid_handoffs = sum(run["handoff_passed"] for run in terminal_runs)
    validated_pathologist_outputs = sum(
        run["pathologist_success"] for run in terminal_runs
    )
    intervention_runs = sum(
        run["guardrail_interventions"] > 0 for run in terminal_runs
    )
    pathologist_input, pathologist_input_count = _reported_tokens(
        terminal_runs, "pathologist_input_tokens"
    )
    extension_input, extension_input_count = _reported_tokens(
        terminal_runs, "extension_input_tokens"
    )
    pathologist_output, pathologist_output_count = _reported_tokens(
        terminal_runs, "pathologist_output_tokens"
    )
    extension_output, extension_output_count = _reported_tokens(
        terminal_runs, "extension_output_tokens"
    )
    input_tokens = pathologist_input + extension_input
    output_tokens = pathologist_output + extension_output
    reported_input_count = pathologist_input_count + extension_input_count
    reported_output_count = pathologist_output_count + extension_output_count
    with st.grid(3, gap="medium"):
        st.metric(
            "Validated agent-call success",
            _percent(valid_agents, total_agent_attempts),
            help=f"{valid_agents} valid outputs of {total_agent_attempts} attempted agent calls",
            border=True,
        )
        st.metric(
            "Validated diagnosis handoff",
            _percent(valid_handoffs, validated_pathologist_outputs),
            help="Validated Pathologist reports passed to the Extension Officer",
            border=True,
        )
        st.metric(
            "Guardrail intervention rate",
            _percent(intervention_runs, len(terminal_runs)),
            help=f"{sum(run['guardrail_interventions'] for run in terminal_runs)} blocked model outputs",
            border=True,
        )
        st.metric(
            "Reported input tokens",
            f"{input_tokens:,}" if reported_input_count else "Not reported",
            help=f"Usage data available for {reported_input_count} agent calls",
            border=True,
        )
        st.metric(
            "Reported output tokens",
            f"{output_tokens:,}" if reported_output_count else "Not reported",
            help=f"Usage data available for {reported_output_count} agent calls",
            border=True,
        )
        st.metric(
            "Cost per request",
            "Not configured",
            help="Configure billing and cost monitoring in IBM Cloud; no price is assumed.",
            border=True,
        )

    _render_quality_metrics(terminal_runs)

    st.subheader("Agent latency trend")
    _render_latency_chart(runs)

    st.subheader("Recent evaluation runs")
    if runs:
        table = pd.DataFrame(
            [
                {
                    "Started (UTC)": run["started_at"],
                    "Status": run["status"],
                    "Failure stage": run["failure_stage"] or "",
                    "Pathologist (ms)": run["pathologist_latency_ms"],
                    "Extension officer (ms)": run["extension_latency_ms"],
                    "Total (ms)": run["total_latency_ms"],
                    "Pathologist label": run["predicted_diagnosis"] or "",
                    "Reference label": run["reference_diagnosis"] or "",
                }
                for run in runs[:50]
            ]
        )
        st.dataframe(
            table,
            hide_index=True,
            alt="Recent agent run statuses, latency, and human reference diagnoses",
        )
    else:
        st.info("No assessment runs have been recorded yet.")

    _render_review_form(runs)

    with st.expander("Metrics not measured or not applicable"):
        st.markdown(
            "- **RAG context precision, recall, relevancy, faithfulness, and groundedness:** "
            "not applicable; this app does not retrieve documents.\n"
            "- **Semantic similarity, ROUGE, and BLEU:** not calculated; approved reference "
            "advisory texts and embedding models are not configured.\n"
            "- **Time to first token:** not available because the chat requests are "
            "non-streaming.\n"
            "- **Monetary cost:** not estimated because model pricing and account discounts "
            "are not configured. Token usage is shown only when IBM reports it.\n"
            "- **Planning, hidden reasoning, bias, toxicity, and comprehensive PII leakage "
            "rates:** not directly measured. Guardrail blocks are counted, but do not "
            "constitute a complete safety audit.\n"
            "- **Multi-agent supervisor/conflict metrics:** not applicable to this fixed "
            "two-agent workflow; only validated handoff success is measured."
        )

    st.caption(
        "Metric history is stored locally in `.agri_doctor/evaluation_metrics.sqlite3`; "
        "only timestamps, run status, latencies, provider-reported token counts, short "
        "diagnosis labels, and optional human ratings are retained (up to 1,000 runs)."
    )
