"""Page 3: Customer Explorer — searchable, filterable customer table with CSV export."""

import streamlit as st

from src.ui import (
    render_footer_disclaimer,
    render_hero,
    render_note,
    render_sidebar_filters,
    safe_load_data,
    setup_page,
)

setup_page("Customer Explorer", icon="🗂️")
render_hero(
    "Customer Explorer",
    "Search, filter, inspect, and download customer records from the dataset.",
)

df = safe_load_data()
if df is None:
    st.stop()

filtered = render_sidebar_filters(df)

render_note(
    "Privacy note: This public sample dataset uses an anonymous identifier (<code>customerID</code>) "
    "for reference only. No personal contact details are stored or exposed."
)

# Search box (matches customerID or key categorical labels)
search_query = st.text_input(
    "Search by Customer ID",
    placeholder="e.g., 7590-VHVEG or 5575",
).strip()

display_df = filtered.copy()
if search_query:
    display_df = display_df[
        display_df["customerID"].astype(str).str.contains(search_query, case=False, na=False)
    ]

# Keep helper columns out of the main export unless useful
preferred_cols = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "tenure",
    "TenureGroup",
    "Contract",
    "InternetService",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "PaperlessBilling",
    "Churn",
]
existing_cols = [c for c in preferred_cols if c in display_df.columns]
show_all = st.checkbox("Show all dataset columns", value=False)
table_df = display_df if show_all else display_df[existing_cols]

st.write(f"Showing **{len(table_df):,}** matching record(s).")

if table_df.empty:
    st.info("No records match your search/filter criteria.")
else:
    st.dataframe(table_df, use_container_width=True, height=440)
    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Filtered Table as CSV",
        data=csv_bytes,
        file_name="churnsense_filtered_customers.csv",
        mime="text/csv",
    )

render_footer_disclaimer()
