from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_processing import OPTIONAL_FIELDS, REQUIRED_FIELDS, process_accident_data


st.set_page_config(
    page_title="Accident Data Analysis MVP",
    page_icon="🚦",
    layout="wide",
)

SAMPLE_DATA_PATH = Path("sample_data/road_accident_dataset.csv")


@st.cache_data
def load_data(uploaded_file) -> pd.DataFrame:
    suffix = uploaded_file.name.lower()
    payload = uploaded_file.getvalue()
    if suffix.endswith(".csv"):
        return pd.read_csv(BytesIO(payload))
    return pd.read_excel(BytesIO(payload))


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_DATA_PATH)


def build_insights(frame: pd.DataFrame) -> list[str]:
    insights: list[str] = []

    if frame.empty:
        return ["No records match the current filters. Adjust the filters to restore the dashboard."]

    if "time_band" in frame.columns:
        busiest_band = frame["time_band"].value_counts().idxmax()
        insights.append(f"Most recorded accidents happened during the {busiest_band.lower()} period.")

    if "severity" in frame.columns and not frame["severity"].empty:
        severity_mix = frame["severity"].value_counts(normalize=True).mul(100).round(1)
        top_severity = severity_mix.index[0]
        insights.append(f"{severity_mix.iloc[0]}% of records are marked as {top_severity.lower()} severity.")

    if "location" in frame.columns and not frame["location"].empty:
        hotspot = frame["location"].value_counts().idxmax()
        hotspot_count = int(frame["location"].value_counts().iloc[0])
        insights.append(f"{hotspot} is currently the top hotspot in the uploaded dataset with {hotspot_count} accidents.")

    if "weather" in frame.columns and frame["weather"].ne("Unknown").any():
        weather_hotspot = (
            frame.loc[frame["weather"].ne("Unknown"), "weather"].value_counts().idxmax()
        )
        insights.append(f"The most common reported weather condition is {weather_hotspot.lower()}.")

    return insights[:4]


def render_quality_summary(quality: dict[str, int]) -> None:
    st.subheader("Data Quality Summary")
    quality_columns = st.columns(4)
    quality_columns[0].metric("Original Rows", quality.get("original_rows", 0))
    quality_columns[1].metric("Clean Rows", quality.get("clean_rows", 0))
    quality_columns[2].metric("Duplicates Removed", quality.get("removed_duplicates", 0))
    quality_columns[3].metric("Invalid Dates Removed", quality.get("removed_invalid_dates", 0))

    st.caption(
        "Rows with missing location or severity are retained and labeled as Unknown so the dashboard remains usable."
    )
    extra_quality = st.columns(3)
    extra_quality[0].metric("Unknown Locations", quality.get("missing_location_rows", 0))
    extra_quality[1].metric("Unknown Severity", quality.get("missing_severity_rows", 0))
    extra_quality[2].metric("Invalid Coordinates", quality.get("invalid_coordinate_rows", 0))


def render_dashboard(frame: pd.DataFrame) -> None:
    st.sidebar.header("Filters")

    min_date = frame["date"].min().date()
    max_date = frame["date"].max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    severity_filter = st.sidebar.multiselect(
        "Severity",
        options=sorted(frame["severity"].dropna().unique().tolist()),
        default=sorted(frame["severity"].dropna().unique().tolist()),
    )
    location_filter = st.sidebar.multiselect(
        "Location",
        options=sorted(frame["location"].dropna().unique().tolist()),
        default=sorted(frame["location"].dropna().unique().tolist()),
    )
    weather_filter = st.sidebar.multiselect(
        "Weather",
        options=sorted(frame["weather"].dropna().unique().tolist()),
        default=sorted(frame["weather"].dropna().unique().tolist()),
    )

    filtered = frame.copy()
    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered = filtered.loc[
            filtered["date"].dt.date.between(start_date, end_date)
        ]

    filtered = filtered.loc[
        filtered["severity"].isin(severity_filter)
        & filtered["location"].isin(location_filter)
        & filtered["weather"].isin(weather_filter)
    ]

    st.title("Accident Data Analysis MVP")
    st.write(
        "Upload a dataset to clean accident records, inspect quality issues, and review a compact dashboard for trends and hotspots."
    )

    kpi_columns = st.columns(4)
    kpi_columns[0].metric("Accidents", len(filtered))
    kpi_columns[1].metric("Fatalities", int(filtered["fatalities"].fillna(0).sum()))
    kpi_columns[2].metric("Injuries", int(filtered["injuries"].fillna(0).sum()))
    kpi_columns[3].metric("Locations", int(filtered["location"].nunique()))

    insight_box = st.container(border=True)
    insight_box.subheader("Quick Insights")
    for insight in build_insights(filtered):
        insight_box.write(f"- {insight}")

    if filtered.empty:
        st.warning("No rows remain after filtering. Clear one or more filters to continue exploring the dataset.")
        return

    export_frame = filtered.copy()
    if "date" in export_frame.columns:
        export_frame["date"] = export_frame["date"].dt.strftime("%Y-%m-%d")

    st.download_button(
        "Download Filtered Records",
        data=export_frame.to_csv(index=False).encode("utf-8"),
        file_name="filtered_accidents.csv",
        mime="text/csv",
    )

    left_chart, right_chart = st.columns(2)

    severity_chart = (
        filtered.groupby("severity", dropna=False)
        .size()
        .reset_index(name="accidents")
        .sort_values("accidents", ascending=False)
    )
    left_chart.plotly_chart(
        px.bar(
            severity_chart,
            x="severity",
            y="accidents",
            color="severity",
            title="Accidents by Severity",
        ),
        use_container_width=True,
    )

    trend_chart = (
        filtered.groupby(filtered["date"].dt.to_period("M").astype(str))
        .size()
        .reset_index(name="accidents")
        .rename(columns={"date": "month", "index": "month"})
    )
    right_chart.plotly_chart(
        px.line(
            trend_chart,
            x="month",
            y="accidents",
            markers=True,
            title="Monthly Accident Trend",
        ),
        use_container_width=True,
    )

    lower_left, lower_right = st.columns(2)

    time_chart = (
        filtered.groupby("time_band", dropna=False)
        .size()
        .reset_index(name="accidents")
    )
    lower_left.plotly_chart(
        px.pie(
            time_chart,
            names="time_band",
            values="accidents",
            title="Accidents by Time Band",
        ),
        use_container_width=True,
    )

    hotspot_table = (
        filtered.groupby("location", dropna=False)
        .size()
        .reset_index(name="accidents")
        .sort_values("accidents", ascending=False)
        .head(10)
    )
    lower_right.plotly_chart(
        px.bar(
            hotspot_table,
            x="location",
            y="accidents",
            title="Top 10 Accident Hotspots",
        ),
        use_container_width=True,
    )

    st.subheader("Hotspot Table")
    st.dataframe(hotspot_table, use_container_width=True, hide_index=True)

    if filtered["latitude"].notna().any() and filtered["longitude"].notna().any():
        st.subheader("Map View")
        map_frame = filtered.dropna(subset=["latitude", "longitude"]).copy()
        st.map(map_frame[["latitude", "longitude"]])
    else:
        st.info("Map view is unavailable for this dataset because usable coordinates were not found.")

    st.subheader("Filtered Records")
    st.dataframe(filtered.head(200), use_container_width=True, hide_index=True)


def main() -> None:
    st.sidebar.title("Dataset Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload accident dataset",
        type=["csv", "xlsx", "xls"],
        help="The app supports CSV and Excel files. Required columns: date, severity, location.",
    )
    use_sample_data = st.sidebar.checkbox(
        "Use bundled sample dataset",
        value=False,
        help="Loads a demo CSV included with the project so the MVP can be explored immediately.",
    )

    with st.expander("Expected Input Schema", expanded=True):
        st.write("Required fields")
        st.code(", ".join(REQUIRED_FIELDS))
        st.write("Optional fields")
        st.code(", ".join(OPTIONAL_FIELDS))
        st.caption("Common alternate column names are mapped automatically during upload.")

    if uploaded_file is None and not use_sample_data:
        st.title("Accident Data Analysis MVP")
        st.write(
            "Upload a CSV or Excel file from the sidebar to begin. The app will validate the schema, clean the records, and render the analysis dashboard."
        )
        if SAMPLE_DATA_PATH.exists():
            st.caption("Tip: enable 'Use bundled sample dataset' in the sidebar to explore the MVP immediately.")
        return

    raw_frame = load_sample_data() if use_sample_data and uploaded_file is None else load_data(uploaded_file)
    result = process_accident_data(raw_frame)

    if result.missing_required:
        st.error(
            "The uploaded file is missing required fields: "
            + ", ".join(result.missing_required)
        )
        if result.applied_mapping:
            st.caption(f"Detected column mapping: {result.applied_mapping}")
        return

    render_quality_summary(result.quality)
    if result.applied_mapping:
        st.caption(f"Detected column mapping: {result.applied_mapping}")
    render_dashboard(result.data)


if __name__ == "__main__":
    main()
