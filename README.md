# Accident Data Analysis MVP

This project is a lightweight MVP for accident data analysis. It focuses on:

- uploading a CSV or Excel dataset
- optionally using the bundled `road_accident_dataset.csv`
- validating a minimum schema
- cleaning common data quality issues
- showing a small dashboard of KPIs, trends, and hotspots

## MVP Features

- Schema validation for required columns: `date`, `severity`, `location`
- Automatic column alias mapping for common variations like `accident_date`, `lat`, and `lng`
- Data cleaning for duplicates, invalid dates, missing categories, and invalid coordinates
- Sidebar filters for date range, severity, location, and weather
- One-click export of filtered dashboard data
- Dashboard with KPIs, monthly trend, severity split, time-of-day analysis, hotspot ranking, and optional map view

## Project Structure

```text
Accident Analysis/
|-- app.py
|-- sample_data/
|   `-- sample_accidents.csv
|-- requirements.txt
|-- README.md
`-- src/
    `-- data_processing.py
```

## Run Locally

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
streamlit run app.py
```

4. In the sidebar, either upload your own file or enable the bundled sample dataset (`road_accident_dataset.csv`).

## Run Tests

Use the standard library test suite:

```bash
python -m unittest discover -s tests -v
```

## Expected Dataset

Required columns:

- `date`
- `severity`
- `location`

Optional columns:

- `time`
- `latitude`
- `longitude`
- `vehicle_type`
- `weather`
- `road_type`
- `injuries`
- `fatalities`

The app also accepts common alternate column names and maps them automatically.

## Known MVP Limits

- Insights are descriptive and rule-based, not predictive
- The map requires valid latitude and longitude columns
- Large files may need performance optimization in a later iteration
