from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


REQUIRED_FIELDS = ["date", "severity", "location"]
OPTIONAL_FIELDS = [
    "time",
    "latitude",
    "longitude",
    "vehicle_type",
    "weather",
    "road_type",
    "injuries",
    "fatalities",
]

COLUMN_ALIASES = {
    "date": ["date", "accident_date", "crash_date", "incident_date"],
    "time": ["time", "accident_time", "crash_time", "incident_time", "time_of_day"],
    "severity": ["severity", "accident_severity", "crash_severity"],
    "location": ["location", "place", "area", "district", "city", "address"],
    "latitude": ["latitude", "lat", "y"],
    "longitude": ["longitude", "lng", "lon", "long", "x"],
    "vehicle_type": ["vehicle_type", "vehicle", "vehicle_category", "mode"],
    "weather": ["weather", "weather_condition", "weather_conditions", "climate"],
    "road_type": ["road_type", "road", "road_condition", "street_type"],
    "injuries": ["injuries", "injury_count", "persons_injured", "number_of_injuries"],
    "fatalities": ["fatalities", "deaths", "killed", "persons_killed", "number_of_fatalities"],
}

SEVERITY_MAP = {
    "fatal": "Fatal",
    "high": "Severe",
    "severe": "Severe",
    "serious": "Severe",
    "major": "Severe",
    "medium": "Moderate",
    "moderate": "Moderate",
    "minor": "Minor",
    "low": "Minor",
}


@dataclass
class ProcessingResult:
    data: pd.DataFrame
    quality: dict[str, int]
    missing_required: list[str]
    applied_mapping: dict[str, str]


def _normalize_column_name(column: str) -> str:
    return (
        column.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def map_columns(columns: Iterable[str]) -> dict[str, str]:
    normalized_to_original = {_normalize_column_name(col): col for col in columns}
    mapping: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            original = normalized_to_original.get(alias)
            if original:
                mapping[original] = canonical
                break

    return mapping


def validate_columns(frame: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    mapping = map_columns(frame.columns)
    renamed = _apply_derived_fields(frame.rename(columns=mapping))
    missing = [field for field in REQUIRED_FIELDS if field not in renamed.columns]
    return missing, mapping


def _normalize_text(series: pd.Series, default: str = "Unknown") -> pd.Series:
    cleaned = series.astype("string").str.strip()
    cleaned = cleaned.replace({"": pd.NA, "nan": pd.NA, "none": pd.NA, "null": pd.NA})
    return cleaned.fillna(default)


def _apply_derived_fields(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    if "date" not in frame.columns and {"Year", "Month"}.issubset(frame.columns):
        year = pd.to_numeric(frame["Year"], errors="coerce")
        month_name = frame["Month"].astype("string").str.strip()
        date_text = year.astype("Int64").astype("string") + "-" + month_name + "-01"
        frame["date"] = pd.to_datetime(date_text, format="%Y-%B-%d", errors="coerce")

    if "location" not in frame.columns:
        region_series = frame.get("Region")
        country_series = frame.get("Country")
        if region_series is not None and country_series is not None:
            region_text = _normalize_text(region_series, default="")
            country_text = _normalize_text(country_series, default="")
            combined = (region_text + " - " + country_text).str.strip(" -")
            frame["location"] = combined.replace({"": pd.NA}).fillna("Unknown")
        elif region_series is not None:
            frame["location"] = _normalize_text(region_series)
        elif country_series is not None:
            frame["location"] = _normalize_text(country_series)

    return frame


def _derive_hour_bucket(frame: pd.DataFrame) -> pd.DataFrame:
    if "time" not in frame.columns:
        frame["hour"] = pd.NA
        frame["time_band"] = "Unknown"
        return frame

    normalized_time = frame["time"].astype("string").str.strip()
    descriptor_map = {
        "morning": "Morning",
        "afternoon": "Afternoon",
        "evening": "Evening",
        "night": "Night",
    }
    descriptor_values = normalized_time.str.lower().map(descriptor_map)

    parsed_time = pd.to_datetime(normalized_time, format="%H:%M:%S", errors="coerce")
    parsed_time = parsed_time.fillna(pd.to_datetime(normalized_time, format="%H:%M", errors="coerce"))
    frame["hour"] = parsed_time.dt.hour

    def label_hour(hour: float | int | None) -> str:
        if pd.isna(hour):
            return "Unknown"
        if 5 <= hour < 12:
            return "Morning"
        if 12 <= hour < 17:
            return "Afternoon"
        if 17 <= hour < 21:
            return "Evening"
        return "Night"

    frame["time_band"] = frame["hour"].apply(label_hour)
    frame.loc[frame["time_band"].eq("Unknown") & descriptor_values.notna(), "time_band"] = descriptor_values
    return frame


def process_accident_data(frame: pd.DataFrame) -> ProcessingResult:
    original_rows = len(frame)
    frame = frame.copy()
    missing_required, mapping = validate_columns(frame)
    frame = _apply_derived_fields(frame.rename(columns=mapping))

    if missing_required:
        return ProcessingResult(
            data=frame,
            quality={},
            missing_required=missing_required,
            applied_mapping=mapping,
        )

    duplicate_rows = int(frame.duplicated().sum())
    frame = frame.drop_duplicates()

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    invalid_dates = int(frame["date"].isna().sum())
    frame = frame.dropna(subset=["date"])

    frame["severity"] = _normalize_text(frame["severity"])
    frame["severity"] = (
        frame["severity"].str.lower().map(SEVERITY_MAP).fillna(frame["severity"].str.title())
    )
    frame["location"] = _normalize_text(frame["location"])

    for optional in ["weather", "road_type", "vehicle_type"]:
        if optional in frame.columns:
            frame[optional] = _normalize_text(frame[optional])
        else:
            frame[optional] = "Unknown"

    for numeric_column in ["injuries", "fatalities", "latitude", "longitude"]:
        if numeric_column in frame.columns:
            frame[numeric_column] = pd.to_numeric(frame[numeric_column], errors="coerce")
        else:
            frame[numeric_column] = pd.NA

    invalid_coordinates = 0
    if {"latitude", "longitude"}.issubset(frame.columns):
        valid_coordinates = frame["latitude"].between(-90, 90) & frame["longitude"].between(-180, 180)
        invalid_coordinates = int((~valid_coordinates & frame["latitude"].notna() & frame["longitude"].notna()).sum())
        frame.loc[~valid_coordinates, ["latitude", "longitude"]] = pd.NA

    frame = _derive_hour_bucket(frame)
    frame["month"] = frame["date"].dt.strftime("%b")
    frame["day_name"] = frame["date"].dt.day_name()
    frame["year"] = frame["date"].dt.year

    missing_location = int(frame["location"].eq("Unknown").sum())
    missing_severity = int(frame["severity"].eq("Unknown").sum())

    quality = {
        "original_rows": int(original_rows),
        "clean_rows": int(len(frame)),
        "removed_duplicates": duplicate_rows,
        "removed_invalid_dates": invalid_dates,
        "missing_location_rows": missing_location,
        "missing_severity_rows": missing_severity,
        "invalid_coordinate_rows": invalid_coordinates,
    }

    return ProcessingResult(
        data=frame.sort_values("date"),
        quality=quality,
        missing_required=[],
        applied_mapping=mapping,
    )
