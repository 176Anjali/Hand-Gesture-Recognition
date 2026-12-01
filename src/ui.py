from __future__ import annotations

import streamlit as st


def page_heading(title: str, subtitle: str) -> None:
    st.markdown(f"## {title}")
    st.caption(subtitle)


def distribution_chart(distribution, *, height: int = 260) -> None:
    if distribution.empty:
        st.info("No dataset samples yet.")
        return
    chart_data = distribution.rename("Samples").to_frame()
    st.bar_chart(chart_data, height=height, color="#a78bfa")


def metric_row(items: list[tuple[str, object, str | None]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        column.metric(label, value, help=help_text)
