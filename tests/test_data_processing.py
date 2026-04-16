from __future__ import annotations

import unittest

import pandas as pd

from src.data_processing import process_accident_data, validate_columns


class ValidateColumnsTests(unittest.TestCase):
    def test_alias_mapping_detects_required_fields(self) -> None:
        frame = pd.DataFrame(
            columns=[
                "accident_date",
                "crash_severity",
                "city",
                "lat",
                "lng",
                "weather_condition",
            ]
        )

        missing, mapping = validate_columns(frame)

        self.assertEqual(missing, [])
        self.assertEqual(mapping["accident_date"], "date")
        self.assertEqual(mapping["crash_severity"], "severity")
        self.assertEqual(mapping["city"], "location")
        self.assertEqual(mapping["lat"], "latitude")
        self.assertEqual(mapping["lng"], "longitude")

    def test_missing_required_fields_are_reported(self) -> None:
        frame = pd.DataFrame(columns=["date", "severity"])

        missing, _ = validate_columns(frame)

        self.assertEqual(missing, ["location"])

    def test_derived_year_month_and_region_country_satisfy_required_fields(self) -> None:
        frame = pd.DataFrame(
            columns=[
                "Year",
                "Month",
                "Accident Severity",
                "Region",
                "Country",
                "Time of Day",
            ]
        )

        missing, mapping = validate_columns(frame)

        self.assertEqual(missing, [])
        self.assertEqual(mapping["Accident Severity"], "severity")
        self.assertEqual(mapping["Time of Day"], "time")


class ProcessAccidentDataTests(unittest.TestCase):
    def test_processing_cleans_duplicates_invalid_dates_and_categories(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "accident_date": "2024-01-10",
                    "severity": "fatal",
                    "location": "Main Road",
                    "time": "18:30",
                    "lat": 12.9,
                    "lng": 77.6,
                    "weather_condition": "Rain",
                    "injury_count": 2,
                    "deaths": 1,
                },
                {
                    "accident_date": "2024-01-10",
                    "severity": "fatal",
                    "location": "Main Road",
                    "time": "18:30",
                    "lat": 12.9,
                    "lng": 77.6,
                    "weather_condition": "Rain",
                    "injury_count": 2,
                    "deaths": 1,
                },
                {
                    "accident_date": "bad-date",
                    "severity": "minor",
                    "location": "2nd Ave",
                    "time": "09:15",
                    "lat": 999,
                    "lng": 77.5,
                },
                {
                    "accident_date": "2024-02-11",
                    "severity": "serious",
                    "location": "2nd Ave",
                    "time": "09:15",
                    "lat": 13.0,
                    "lng": 77.5,
                    "weather_condition": "Clear",
                    "injury_count": 1,
                    "deaths": 0,
                },
            ]
        )

        result = process_accident_data(frame)

        self.assertEqual(result.missing_required, [])
        self.assertEqual(result.quality["original_rows"], 4)
        self.assertEqual(result.quality["clean_rows"], 2)
        self.assertEqual(result.quality["removed_duplicates"], 1)
        self.assertEqual(result.quality["removed_invalid_dates"], 1)
        self.assertEqual(result.data["severity"].tolist(), ["Fatal", "Severe"])
        self.assertEqual(result.data["time_band"].tolist(), ["Evening", "Morning"])

    def test_invalid_coordinates_are_cleared_and_counted(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "date": "2024-03-01",
                    "severity": "minor",
                    "location": "Ring Road",
                    "latitude": 120.0,
                    "longitude": 200.0,
                },
                {
                    "date": "2024-03-02",
                    "severity": "minor",
                    "location": "Town Hall",
                    "latitude": 12.5,
                    "longitude": 77.1,
                },
            ]
        )

        result = process_accident_data(frame)

        self.assertEqual(result.quality["invalid_coordinate_rows"], 1)
        self.assertTrue(pd.isna(result.data.iloc[0]["latitude"]))
        self.assertTrue(pd.isna(result.data.iloc[0]["longitude"]))
        self.assertEqual(result.data.iloc[1]["latitude"], 12.5)
        self.assertEqual(result.data.iloc[1]["longitude"], 77.1)

    def test_missing_required_fields_short_circuit_processing(self) -> None:
        frame = pd.DataFrame([{"date": "2024-01-01", "severity": "minor"}])

        result = process_accident_data(frame)

        self.assertEqual(result.missing_required, ["location"])
        self.assertEqual(result.quality, {})

    def test_real_dataset_shape_is_derived_successfully(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "Country": "USA",
                    "Year": 2002,
                    "Month": "October",
                    "Time of Day": "Evening",
                    "Road Type": "Street",
                    "Weather Conditions": "Windy",
                    "Accident Severity": "Moderate",
                    "Number of Injuries": 8,
                    "Number of Fatalities": 2,
                    "Region": "Europe",
                },
                {
                    "Country": "UK",
                    "Year": 2014,
                    "Month": "December",
                    "Time of Day": "Afternoon",
                    "Road Type": "Street",
                    "Weather Conditions": "Clear",
                    "Accident Severity": "Minor",
                    "Number of Injuries": 6,
                    "Number of Fatalities": 1,
                    "Region": "North America",
                },
            ]
        )

        result = process_accident_data(frame)

        self.assertEqual(result.missing_required, [])
        self.assertEqual(result.quality["clean_rows"], 2)
        self.assertEqual(result.data["location"].tolist(), ["Europe - USA", "North America - UK"])
        self.assertEqual(result.data["time_band"].tolist(), ["Evening", "Afternoon"])
        self.assertEqual(result.data["weather"].tolist(), ["Windy", "Clear"])
        self.assertEqual(result.data["fatalities"].tolist(), [2, 1])


if __name__ == "__main__":
    unittest.main()
