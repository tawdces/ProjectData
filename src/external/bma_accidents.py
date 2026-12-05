"""Scrape public BMA accident summaries through the interactive dashboard.

The dashboard's public database page requires a sign-in. This collector uses
the public date filters and captures the summary responses the dashboard loads
for each day. It stores district totals and 3-hour citywide accident counts;
it does not collect individual incident records.
"""
import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from src.config import (
    BMA_ACCIDENTS_BY_DISTRICT,
    BMA_ACCIDENTS_BY_TIME,
    BMA_ACCIDENTS_DAILY,
    BMA_ACCIDENTS_MANIFEST,
    DETECTIONS_YOLO11M,
)

DASHBOARD_URL = "https://accidents-ttd.bangkok.go.th/dashboard"
SOURCE_NAME = "BMA Accidents dashboard"
MONTH_ABBREVIATIONS_TH = (
    "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
    "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.",
)


def _thai_date(value: date) -> str:
    """Format a date as the Thai Buddhist-era text accepted by the page inputs."""
    buddhist_year = value.year + 543
    return f"{value.day} {MONTH_ABBREVIATIONS_TH[value.month - 1]} {buddhist_year % 100:02d}"


def _query_dates(url: str) -> tuple[str | None, str | None]:
    query = parse_qs(urlparse(url).query)
    return query.get("start_date", [None])[0], query.get("end_date", [None])[0]


def _response_matches(response, endpoint: str, day: date) -> bool:
    path = urlparse(response.url).path.rstrip("/").rsplit("/", 1)[-1]
    start, end = _query_dates(response.url)
    return path == endpoint and start == day.isoformat() and end == day.isoformat()


def _flatten_time_buckets(payload: dict, day: date) -> list[dict]:
    data = payload.get("data") or {}
    categories = data.get("categories") or []
    items = data.get("items") or []
    if not categories or len(items) < 2:
        raise ValueError(f"Unexpected time-of-day response structure for {day}.")

    # The dashboard reports two accident groups in this order: with deaths,
    # then without deaths. Their counts are accidents, not casualty totals.
    fatal_counts = items[0].get("count") or []
    nonfatal_counts = items[1].get("count") or []
    if len(fatal_counts) != len(categories) or len(nonfatal_counts) != len(categories):
        raise ValueError(f"Dashboard time buckets do not align for {day}.")

    rows = []
    for label, fatal, nonfatal in zip(categories, fatal_counts, nonfatal_counts):
        start_hour = int(label.split(":", 1)[0])
        rows.append(
            {
                "date": day.isoformat(),
                "period_start_hour": start_hour,
                "time_period": label,
                "total_accidents": int(fatal) + int(nonfatal),
                "fatal_accidents": int(fatal),
                "nonfatal_accidents": int(nonfatal),
            }
        )
    return rows


def _flatten_districts(payload: dict, day: date) -> list[dict]:
    data = payload.get("data") or []
    if not data:
        raise ValueError(f"Dashboard returned no district rows for {day}.")
    return [
        {
            "date": day.isoformat(),
            "district_geocode": row.get("geocode"),
            "district": row.get("district"),
            "total_accidents": row.get("total"),
            "deaths": row.get("death"),
            "injured_people": row.get("injured"),
            "accidents_with_deaths": row.get("death_times"),
            "accidents_with_injuries": row.get("injury_times"),
            "severity_score": row.get("severity_value"),
            "severity_index": row.get("severity"),
        }
        for row in data
    ]


def _flatten_daily(payload: dict, day: date, time_rows: list[dict]) -> dict:
    metrics = {row.get("id"): row.get("current") for row in (payload.get("data") or [])}
    return {
        "date": day.isoformat(),
        "total_accidents": metrics.get(1),
        "deaths": metrics.get(3),
        "injured_people": metrics.get(4),
        "severity_score": metrics.get(6),
        "fatal_accidents": sum(row["fatal_accidents"] for row in time_rows),
        "nonfatal_accidents": sum(row["nonfatal_accidents"] for row in time_rows),
    }


def collect_dashboard(start: date, end: date, browser_channel: str | None = None):
    """Use the dashboard's date controls and collect the responses its charts load."""
    if end < start:
        raise ValueError("End date must be on or after start date.")
    if (end - start).days > 366:
        raise ValueError("A single collection is limited to 367 calendar days.")

    time_rows = []
    district_rows = []
    daily_rows = []
    days = []
    current = start
    while current <= end:
        days.append(current)
        current += timedelta(days=1)

    with sync_playwright() as playwright:
        launch_options = {"headless": True}
        if browser_channel:
            launch_options["channel"] = browser_channel
        browser = playwright.chromium.launch(**launch_options)
        try:
            for day in days:
                # A fresh dashboard page per day avoids overlapping filter
                # updates when moving from one adjacent date to the next.
                page = browser.new_page()
                page.goto(DASHBOARD_URL, wait_until="domcontentloaded", timeout=60_000)
                date_inputs = page.locator("input")
                date_inputs.nth(0).wait_for(state="visible", timeout=30_000)
                if date_inputs.count() < 2:
                    raise RuntimeError("Could not find the dashboard's start/end date controls.")
                date_text = _thai_date(day)
                try:
                    with page.expect_response(
                        lambda response: _response_matches(response, "get_compare", day), timeout=60_000
                    ) as compare_response:
                        with page.expect_response(
                            lambda response: _response_matches(response, "get_by_district", day), timeout=60_000
                        ) as district_response:
                            with page.expect_response(
                                lambda response: _response_matches(response, "get_by_time", day), timeout=60_000
                            ) as time_response:
                                date_inputs.nth(0).fill(date_text)
                                date_inputs.nth(0).press("Enter")
                                date_inputs.nth(1).fill(date_text)
                                date_inputs.nth(1).press("Enter")
                    time_payload = time_response.value.json()
                    district_payload = district_response.value.json()
                    compare_payload = compare_response.value.json()
                except PlaywrightTimeoutError as exc:
                    raise TimeoutError(f"Timed out waiting for BMA dashboard data for {day}.") from exc

                for payload in (time_payload, district_payload, compare_payload):
                    if not payload.get("success"):
                        raise ValueError(f"BMA dashboard returned an error for {day}: {payload}")
                daily_time_rows = _flatten_time_buckets(time_payload, day)
                daily_district_rows = _flatten_districts(district_payload, day)
                time_rows.extend(daily_time_rows)
                district_rows.extend(daily_district_rows)
                daily_summary = _flatten_daily(compare_payload, day, daily_time_rows)
                district_accidents = sum(int(row["total_accidents"] or 0) for row in daily_district_rows)
                daily_summary["district_accidents_reported"] = district_accidents
                daily_summary["unassigned_accidents"] = max(
                    0, int(daily_summary["total_accidents"] or 0) - district_accidents
                )
                daily_rows.append(daily_summary)
                print(f"collected BMA accident summaries for {day}")
                page.close()
        finally:
            browser.close()

    district_names = {
        row["district_geocode"]: row["district"]
        for row in district_rows
    }
    existing_district_day = {
        (row["date"], row["district_geocode"]) for row in district_rows
    }
    for day in days:
        for geocode, district in district_names.items():
            if (day.isoformat(), geocode) not in existing_district_day:
                district_rows.append(
                    {
                        "date": day.isoformat(),
                        "district_geocode": geocode,
                        "district": district,
                        "total_accidents": 0,
                        "deaths": 0,
                        "injured_people": 0,
                        "accidents_with_deaths": 0,
                        "accidents_with_injuries": 0,
                        "severity_score": 0,
                        "severity_index": None,
                    }
                )
    district_rows.sort(key=lambda row: (row["date"], row["district_geocode"]))

    return (
        pd.DataFrame(time_rows),
        pd.DataFrame(district_rows),
        pd.DataFrame(daily_rows),
    )


def _default_range(detections_path: Path) -> tuple[date, date]:
    if not detections_path.is_file():
        raise FileNotFoundError(f"Detections CSV not found: {detections_path}")
    detections = pd.read_csv(detections_path, usecols=["timestamp"])
    timestamps = pd.to_datetime(detections["timestamp"], errors="coerce").dropna()
    if timestamps.empty:
        raise ValueError(f"No valid timestamps in {detections_path}.")
    return timestamps.min().date(), timestamps.max().date()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detections", type=Path, default=DETECTIONS_YOLO11M)
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--browser", choices=("chromium", "chrome", "msedge"), default="chromium")
    parser.add_argument("--time-output", type=Path, default=BMA_ACCIDENTS_BY_TIME)
    parser.add_argument("--district-output", type=Path, default=BMA_ACCIDENTS_BY_DISTRICT)
    parser.add_argument("--daily-output", type=Path, default=BMA_ACCIDENTS_DAILY)
    parser.add_argument("--manifest-output", type=Path, default=BMA_ACCIDENTS_MANIFEST)
    args = parser.parse_args()

    default_start, default_end = _default_range(args.detections)
    start = args.start or default_start
    end = args.end or default_end
    channel = None if args.browser == "chromium" else args.browser
    time_data, district_data, daily_data = collect_dashboard(start, end, channel)

    outputs = (
        (args.time_output, time_data),
        (args.district_output, district_data),
        (args.daily_output, daily_data),
    )
    for path, data in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"wrote {len(data)} rows to {path}")

    manifest = {
        "source": SOURCE_NAME,
        "source_url": DASHBOARD_URL,
        "source_data_credit": "บริษัท กลางคุ้มครองผู้ประสบภัย จำกัด; มูลนิธิศูนย์ข้อมูลจราจรอัจฉริยะไทย",
        "collected_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "time_rows": len(time_data),
        "district_rows": len(district_data),
        "daily_rows": len(daily_data),
        "granularity_note": "Public dashboard summaries only; individual accident records are behind sign-in. District totals are daily; time-of-day totals use 3-hour bins citywide.",
    }
    args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote collection manifest to {args.manifest_output}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit(str(exc))
