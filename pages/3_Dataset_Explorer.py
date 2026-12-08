from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_manager import (
    DATA_COLUMNS,
    FEATURE_COLUMNS,
    class_distribution,
    delete_dataset_label,
    delete_dataset_rows,
    load_dataset,
)
from src.ui import distribution_chart, metric_row, page_heading


page_heading(
    "Dataset Explorer",
    "Filter, inspect, export, and carefully remove labeled landmark samples.",
)

try:
    dataset = load_dataset()
except (OSError, ValueError) as error:
    st.error(f"Could not load dataset: {error}")
    st.stop()

deletion_notice = st.session_state.pop("dataset_deletion_notice", None)
if deletion_notice:
    st.success(deletion_notice)

metric_row([
    ("Samples", f"{len(dataset):,}", None),
    ("Classes", f"{dataset['label'].nunique() if not dataset.empty else 0:,}", None),
    ("Features per hand", "63", "21 landmarks × X, Y, Z"),
])

st.subheader("Distribution")
distribution_chart(class_distribution(dataset))

if dataset.empty:
    st.info("No samples are available to explore.")
    st.stop()

left, right = st.columns([1, 2])
with left:
    selected_gesture = st.selectbox(
        "Filter by gesture",
        ["All gestures", *sorted(dataset["label"].unique())],
    )
with right:
    query = st.text_input("Search labels or feature values", placeholder="Type to filter rows")

filtered = dataset.copy()
if selected_gesture != "All gestures":
    filtered = filtered[filtered["label"] == selected_gesture]
if query:
    label_match = filtered["label"].str.contains(query, case=False, na=False)
    numeric_query = pd.to_numeric(query, errors="coerce")
    if pd.notna(numeric_query):
        feature_match = filtered[FEATURE_COLUMNS].eq(numeric_query).any(axis=1)
        filtered = filtered[label_match | feature_match]
    else:
        filtered = filtered[label_match]

st.caption(f"Showing {len(filtered):,} of {len(dataset):,} samples.")
st.dataframe(filtered[DATA_COLUMNS], use_container_width=True, height=380, hide_index=True)
st.download_button(
    "Download current dataset",
    dataset[DATA_COLUMNS].to_csv(index=False).encode("utf-8"),
    file_name="gestures.csv",
    mime="text/csv",
)

st.subheader("Missing-value analysis")
missing = dataset[DATA_COLUMNS].isna().sum()
st.dataframe(
    missing.rename_axis("Column").rename("Missing values").reset_index(),
    use_container_width=True,
    hide_index=True,
)
with st.expander("Landmark feature map"):
    st.write(
        "Each sample stores 21 MediaPipe hand landmarks in wrist-relative, "
        "scale-normalized XYZ coordinates. Feature indices 0–2 are the wrist; "
        "indices 3–62 are the remaining landmarks in MediaPipe order."
    )
    st.code(", ".join(FEATURE_COLUMNS))

st.subheader("Delete selected samples")
st.warning("Deletion is permanent for the active CSV. Download a backup first if needed.")
confirm_delete = st.checkbox(
    "I understand these rows will be removed from the dataset.",
    key=f"confirm_dataset_deletion_{len(dataset)}",
)
editor_data = filtered.reset_index().rename(columns={"index": "row_id"})
editor_data["delete"] = False
edited = st.data_editor(
    editor_data,
    use_container_width=True,
    height=260,
    hide_index=True,
    disabled=["row_id", *DATA_COLUMNS],
    column_config={
        "row_id": st.column_config.NumberColumn("Row", format="%d"),
        "delete": st.column_config.CheckboxColumn("Delete", help="Select rows for removal"),
    },
    key=f"dataset_delete_editor_{len(dataset)}",
)
select_all_label = False
if selected_gesture != "All gestures":
    select_all_label = st.checkbox(
        f"Select all samples labeled exactly `{selected_gesture}`",
        key=f"select_all_label_{selected_gesture}_{len(dataset)}",
    )
    matching_label_rows = dataset.index[dataset["label"].eq(selected_gesture)].tolist()
    selected_rows = matching_label_rows if select_all_label else (
        edited.loc[edited["delete"], "row_id"].astype(int).tolist()
    )
else:
    selected_rows = edited.loc[edited["delete"], "row_id"].astype(int).tolist()

st.caption(f"{len(selected_rows):,} sample(s) selected for deletion.")
if st.button(
    f"Delete {len(selected_rows)} selected sample(s)",
    disabled=not selected_rows or not confirm_delete,
    type="primary",
    key="delete_selected_dataset_samples",
):
    try:
        if select_all_label:
            _, deleted_count = delete_dataset_label(dataset, selected_gesture)
        else:
            delete_dataset_rows(dataset, selected_rows)
            deleted_count = len(selected_rows)
    except (OSError, ValueError) as error:
        st.error(f"Rows were not deleted: {error}")
    else:
        st.session_state["dataset_deletion_notice"] = (
            f"Deleted {deleted_count:,} sample(s)."
        )
        st.rerun()
