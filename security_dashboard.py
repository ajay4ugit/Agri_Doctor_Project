from collections.abc import Sequence

import streamlit as st


_SECURITY_CONTROLS: Sequence[tuple[str, str, str]] = (
    (
        "Prompt-injection defenses",
        "Partial",
        "Crop/region inputs and model outputs are screened for common injection patterns. "
        "Prompts treat image text and agent handoff data as untrusted; heuristic checks "
        "are not comprehensive prompt-injection detection.",
    ),
    (
        "Constrained agent capabilities",
        "Implemented",
        "The workflow has a fixed Pathologist → Extension Officer sequence and exposes no "
        "arbitrary tools, email actions, or user-directed function execution.",
    ),
    (
        "Model output validation",
        "Implemented",
        "Diagnosis output must match a fixed JSON schema. Advisory output is checked for "
        "required sections, sensitive text, unsafe pesticide guidance, and harmful content.",
    ),
    (
        "Secrets and sensitive data",
        "Partial",
        "Credentials come from environment settings and are not displayed or intentionally "
        "sent in prompts. PII and secret checks use patterns and cannot detect every case.",
    ),
    (
        "Image privacy",
        "Implemented",
        "Uploaded images are validated, size-limited, resized, and re-encoded to remove "
        "metadata before the image is sent to IBM watsonx.ai.",
    ),
    (
        "Resource and cost controls",
        "Partial",
        "The app limits requests per process, output tokens, request timeouts, and total "
        "workflow time. It does not enforce an IBM billing budget or cross-process quota.",
    ),
    (
        "Human oversight",
        "Implemented",
        "Farmers acknowledge the preliminary-assessment notice before inference. Uncertain "
        "results direct farmers to local agricultural experts; outputs are not laboratory "
        "diagnoses.",
    ),
    (
        "Data access and storage",
        "Partial",
        "The local SQLite store uses fixed parameterized queries and retains operational "
        "metrics only. The app does not provide user accounts or role-based access control.",
    ),
    (
        "Audit and monitoring",
        "Partial",
        "A short, session-only event trail and local operational metrics are available. "
        "They are not a tamper-resistant security audit log and do not capture full prompts "
        "or responses.",
    ),
    (
        "Authentication and deployment",
        "Not included",
        "This local demo has no farmer sign-in, authorization system, or production "
        "deployment hardening. Protect access through the hosting environment.",
    ),
)


def render_owasp_security_dashboard() -> None:
    st.title("OWASP Agent Security")
    st.caption(
        "Implementation-oriented guardrail overview for this two-agent app. This is not "
        "an OWASP certification, penetration test, or complete security assessment."
    )
    st.info(
        "Statuses describe controls visible in this codebase. “Partial” means a safeguard "
        "exists but has known limits; it does not imply the risk is fully mitigated."
    )

    for title, status, description in _SECURITY_CONTROLS:
        with st.container(border=True):
            title_column, status_column = st.columns([4, 1])
            title_column.markdown(f"**{title}**")
            status_column.markdown(f"**{status}**")
            st.caption(description)

    st.subheader("Operational boundaries")
    first, second, third = st.columns(3)
    first.metric("Arbitrary tools exposed", "0", border=True)
    second.metric("External retrieval sources", "0", border=True)
    third.metric("Agent workflow steps", "2 fixed agents", border=True)
