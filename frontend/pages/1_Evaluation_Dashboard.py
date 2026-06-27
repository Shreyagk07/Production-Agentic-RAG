"""Evaluation Dashboard page.

Pulls the latest RAGAS metrics from the backend (GET /eval/metrics) and renders
them as metric cards, a bar chart, and a per-sample table. Run the harness with
``python eval/run_eval.py`` to (re)generate the underlying metrics.json.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lib.api import APIClient, default_backend_url

st.set_page_config(page_title="Evaluation Dashboard", page_icon="📊", layout="wide")

st.title("📊 Evaluation Dashboard")
st.caption("RAGAS metrics over the fixed eval set — proof of answer quality, in numbers.")

backend_url = st.text_input("Backend URL", value=default_backend_url())
client = APIClient(backend_url)

col_refresh, _ = st.columns([1, 6])
if col_refresh.button("🔄 Refresh"):
    st.rerun()

# --- Load metrics ------------------------------------------------------------
try:
    data = client.get_metrics()
except Exception:  # noqa: BLE001
    st.warning(
        "No evaluation results found yet.\n\n"
        "Run the harness on the backend, then refresh:\n\n"
        "```\npython eval/run_eval.py\n```"
    )
    st.stop()

metrics: dict[str, float | None] = data.get("metrics", {})

# --- Summary cards -----------------------------------------------------------
st.subheader("Metrics")
cols = st.columns(max(len(metrics), 1))
for col, (name, value) in zip(cols, metrics.items()):
    label = name.replace("_", " ").title()
    col.metric(label, f"{value:.3f}" if isinstance(value, (int, float)) else "N/A")

# --- Bar chart ---------------------------------------------------------------
chart_df = pd.DataFrame(
    {
        "metric": [n.replace("_", " ").title() for n in metrics],
        "score": [v if isinstance(v, (int, float)) else 0.0 for v in metrics.values()],
    }
).set_index("metric")
st.bar_chart(chart_df, height=320)

# --- Run metadata ------------------------------------------------------------
st.caption(
    f"**Model:** {data.get('model', '?')}  ·  **Mode:** {data.get('mode', '?')}  ·  "
    f"**Samples:** {data.get('n_samples', '?')}  ·  **Generated:** {data.get('generated_at', '?')}"
)

# --- Per-sample table --------------------------------------------------------
per_sample = data.get("per_sample", [])
if per_sample:
    st.subheader("Per-sample results")
    df = pd.DataFrame(per_sample)
    # Prefer the most useful columns up front if present.
    preferred = [c for c in ["user_input", "response", "reference"] if c in df.columns]
    metric_cols = [c for c in metrics if c in df.columns]
    ordered = preferred + metric_cols + [c for c in df.columns if c not in preferred + metric_cols]
    st.dataframe(df[ordered], use_container_width=True, hide_index=True)
