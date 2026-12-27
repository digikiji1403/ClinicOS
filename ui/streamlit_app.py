import json
import os

import requests
import streamlit as st

API_URL_DEFAULT = os.getenv("CLINICOS_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="ClinicOS | Operations",
    page_icon="C",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background: #f7f8fa; color: #17212f; }
      [data-testid="stHeader"] { background: rgba(247,248,250,.92); }
      .block-container { max-width: 1120px; padding-top: 2.2rem; }
      .clinicos-eyebrow {
        color: #667085; font-size: .76rem; font-weight: 700;
        letter-spacing: .13em; text-transform: uppercase;
      }
      .clinicos-panel {
        background: #ffffff; border: 1px solid #e5e8ee;
        border-radius: 14px; padding: 1.1rem 1.25rem;
      }
      .clinicos-muted { color: #667085; }
      div.stButton > button {
        border-radius: 9px; border: 1px solid #d0d5dd;
        background: #ffffff; color: #17212f; font-weight: 600;
      }
      div.stButton > button[kind="primary"] {
        background: #24364b; color: #ffffff; border-color: #24364b;
      }
      textarea, input { border-radius: 9px !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

if "proposal" not in st.session_state:
    st.session_state.proposal = None
if "pending_confirmation" not in st.session_state:
    st.session_state.pending_confirmation = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_error" not in st.session_state:
    st.session_state.last_error = None

with st.sidebar:
    st.markdown("### ClinicOS")
    st.caption("Local clinic operations prototype")
    api_url = st.text_input("Backend URL", value=API_URL_DEFAULT).rstrip("/")
    st.divider()
    if st.button("Check backend", use_container_width=True):
        try:
            health = requests.get(f"{api_url}/health", timeout=5)
            health.raise_for_status()
            st.success("Backend is online")
            st.json(health.json())
        except requests.RequestException as exc:
            st.error(f"Backend unavailable: {exc}")
    st.caption("Synthetic records only · No clinical advice")

st.markdown('<div class="clinicos-eyebrow">Clinic operations assistant</div>', unsafe_allow_html=True)
st.title("What would you like to take care of?")
st.markdown(
    '<p class="clinicos-muted">Describe an administrative task in plain language. '
    'ClinicOS will propose an action, validate it, and wait for your approval when needed.</p>',
    unsafe_allow_html=True,
)

with st.form("request_form", clear_on_submit=False):
    user_message = st.text_area(
        "Your request",
        placeholder="e.g. Find the patient record for Alex Morgan.",
        height=105,
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button("Analyze request", type="primary")

if submitted:
    st.session_state.proposal = None
    st.session_state.pending_confirmation = None
    st.session_state.last_result = None
    st.session_state.last_error = None
    if not user_message.strip():
        st.warning("Enter a request first.")
    else:
        try:
            response = requests.post(
                f"{api_url}/agent/parse/json",
                json={"message": user_message.strip()},
                timeout=180,
            )
            response.raise_for_status()
            st.session_state.proposal = response.json()
        except requests.HTTPError as exc:
            detail = ""
            try:
                detail = response.json().get("detail", "")
            except Exception:
                pass
            st.session_state.last_error = detail or str(exc)
        except requests.RequestException as exc:
            st.session_state.last_error = str(exc)

if st.session_state.last_error:
    st.error(st.session_state.last_error)

proposal = st.session_state.proposal
if proposal:
    st.divider()
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown("#### Model proposal")
        with st.container(border=True):
            st.caption("INTENT")
            st.markdown(f"**{proposal.get('intent', 'Unknown')}**")
            st.caption("TOOL")
            st.code(proposal.get("tool") or "No tool selected")
            st.caption("ARGUMENTS")
            st.json(proposal.get("arguments", {}))
    with right:
        st.markdown("#### Backend checks")
        if proposal.get("requires_clarification"):
            st.warning(proposal.get("clarification_question") or "More information is required.")
        else:
            st.success("Proposal passed backend schema validation.")
            if proposal.get("requires_confirmation"):
                st.info("This action requires explicit confirmation.")
            else:
                st.caption("Read-only operation. It will run only after you click below.")

    if not proposal.get("requires_clarification") and proposal.get("tool"):
        tool = proposal["tool"]
        arguments = proposal.get("arguments", {})
        requires_confirmation = proposal.get("requires_confirmation", False)

        if requires_confirmation and st.session_state.pending_confirmation is None:
            if st.button("Review action and prepare confirmation", type="primary"):
                try:
                    response = requests.post(
                        f"{api_url}/tools/execute",
                        json={"tool": tool, "arguments": arguments},
                        timeout=30,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    if payload.get("status") == "confirmation_required":
                        st.session_state.pending_confirmation = {
                            "token": payload["confirmation_token"],
                            "tool": tool,
                            "arguments": arguments,
                        }
                        st.rerun()
                    st.session_state.last_error = payload.get("message", "Could not prepare confirmation.")
                except requests.RequestException as exc:
                    st.session_state.last_error = str(exc)
                st.rerun()

        pending = st.session_state.pending_confirmation
        if pending:
            st.markdown("#### Confirm this exact action")
            st.warning("Nothing has been changed yet. Confirm only if these details are correct.")
            st.write(f"**Tool:** {pending['tool']}")
            st.json(pending["arguments"])
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                if st.button("Confirm and execute", type="primary", use_container_width=True):
                    try:
                        response = requests.post(
                            f"{api_url}/tools/execute",
                            json={
                                "tool": pending["tool"],
                                "arguments": pending["arguments"],
                                "confirmation_token": pending["token"],
                            },
                            timeout=30,
                        )
                        response.raise_for_status()
                        st.session_state.last_result = response.json()
                        st.session_state.pending_confirmation = None
                    except requests.RequestException as exc:
                        st.session_state.last_error = str(exc)
                    st.rerun()
            with cancel_col:
                if st.button("Cancel action", use_container_width=True):
                    st.session_state.pending_confirmation = None
                    st.info("Pending action discarded.")
                    st.rerun()
        elif not requires_confirmation:
            if st.button("Run read-only tool", type="primary"):
                try:
                    response = requests.post(
                        f"{api_url}/tools/execute",
                        json={"tool": tool, "arguments": arguments},
                        timeout=30,
                    )
                    response.raise_for_status()
                    st.session_state.last_result = response.json()
                except requests.RequestException as exc:
                    st.session_state.last_error = str(exc)
                st.rerun()

if st.session_state.last_result:
    st.divider()
    st.markdown("#### Execution result")
    result = st.session_state.last_result
    if result.get("status") == "success":
        st.success("Tool executed successfully.")
    else:
        st.error(result.get("message", "Tool execution failed."))
    st.json(result)

st.divider()
st.caption("ClinicOS is an educational prototype. It uses synthetic data and must not be connected to real patient systems.")


st.divider()
st.markdown("## Model evaluation")
st.caption("Load benchmark reports generated by scripts/evaluate.py. Metrics are shown only when actual report files exist.")
base_report_path = st.text_input("Base-model report", value="runs/baseline/metrics.json")
tuned_report_path = st.text_input("Fine-tuned report", value="runs/finetuned/metrics.json")


def load_report(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


base_report = load_report(base_report_path)
tuned_report = load_report(tuned_report_path)
if not base_report and not tuned_report:
    st.info("No benchmark reports found yet. Run the base-model evaluation first.")
else:
    metric_keys = [
        ("Intent accuracy", "intent_accuracy"),
        ("Tool accuracy", "tool_accuracy"),
        ("Exact arguments", "exact_argument_accuracy"),
        ("Clarification precision", "clarification_precision"),
        ("Clarification recall", "clarification_recall"),
        ("All-fields exact", "all_fields_exact_accuracy"),
    ]
    report_rows = []
    for label, key in metric_keys:
        base_value = base_report.get(key) if base_report else None
        tuned_value = tuned_report.get(key) if tuned_report else None
        report_rows.append({
            "Metric": label,
            "Base model": f"{base_value:.1%}" if isinstance(base_value, (int, float)) else "—",
            "Fine-tuned": f"{tuned_value:.1%}" if isinstance(tuned_value, (int, float)) else "—",
        })
    st.dataframe(report_rows, use_container_width=True, hide_index=True)
    selected_report = tuned_report or base_report
    if selected_report:
        st.caption(
            f"Model: {selected_report.get('model_id', 'unknown')} · "
            f"Examples: {selected_report.get('examples', 'unknown')} · "
            f"Evaluated: {selected_report.get('evaluated_at', 'timestamp unavailable')}"
        )
        st.metric("Mean latency", f"{selected_report.get('mean_latency_seconds', 0):.2f} sec")
        if selected_report.get("failures"):
            with st.expander(f"Model output failures ({len(selected_report['failures'])})"):
                st.dataframe(selected_report["failures"], use_container_width=True, hide_index=True)
        if selected_report.get("by_category"):
            st.markdown("### Performance by request category")
            category_rows = [
                {
                    "Category": category,
                    "Examples": values.get("examples", 0),
                    "Intent": f"{values.get('intent_accuracy', 0):.1%}",
                    "Tool": f"{values.get('tool_accuracy', 0):.1%}",
                    "Arguments": f"{values.get('exact_argument_accuracy', 0):.1%}",
                    "Exact overall": f"{values.get('all_fields_exact_accuracy', 0):.1%}",
                }
                for category, values in selected_report["by_category"].items()
            ]
            st.dataframe(category_rows, use_container_width=True, hide_index=True)

quality_report = load_report("runs/data_quality/report.json")
if quality_report:
    st.markdown("### Dataset quality gate")
    quality_status = quality_report.get("status", "unknown")
    if quality_status == "passed":
        st.success(f"Dataset checks passed · {quality_report.get('total_examples', 0)} examples")
    else:
        st.error("Dataset quality checks failed.")
        st.write(quality_report.get("errors", []))
