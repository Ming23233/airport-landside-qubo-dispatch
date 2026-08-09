"""
02_demand_generator.py

Generate dynamic passenger and vehicle demand time series for the airport
traffic-center dispatch simulation.

Input:
  - outputs/01_model_inputs.json

Outputs:
  - outputs/02_demand_timeseries.csv
  - outputs/02_demand_timeseries.json

The generator creates a 3-hour peak-period demand sequence with 5-minute steps.
Passenger arrivals follow a normalized Gaussian peak curve. Mode split and
vehicle demand are generated from the prepared input assumptions.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
INPUT_PATH = OUT_DIR / "01_model_inputs.json"
CSV_OUTPUT_PATH = OUT_DIR / "02_demand_timeseries.csv"
JSON_OUTPUT_PATH = OUT_DIR / "02_demand_timeseries.json"


VEHICLE_MODES = ["taxi", "online", "private", "bus"]
ALL_MODES = ["taxi", "online", "private", "bus", "metro", "other"]


GENERATOR_CONFIG = {
    "simulation_hours": 3,
    "peak_center_min": 90,
    "peak_sigma_min": 35,
    "random_noise_enabled": False,
    "supply_factor": {
        "taxi": 1.05,
        "online": 1.10,
        "private": 1.00,
        "bus": 1.00,
    },
    "airport_supply_factor_override": {
        "xiaoshan": {
            # Calibrated by available daily inbound vehicle data:
            # taxi about 4000/day, online about 7000/day.
            "taxi": 1.00,
            "online": 1.05,
        },
        "pudong": {},
    },
}


def load_inputs() -> dict:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def gaussian_weights(steps: int, dt_min: int, center_min: float, sigma_min: float) -> list[float]:
    raw = []
    for step in range(steps):
        time_min = step * dt_min
        value = math.exp(-((time_min - center_min) ** 2) / (2 * sigma_min**2))
        raw.append(value)

    total = sum(raw)
    if total <= 0:
        return [1 / steps for _ in range(steps)]
    return [value / total for value in raw]


def busiest_hour_weight(weights: list[float], dt_min: int) -> float:
    """Return the largest normalized weight sum over any continuous 60-minute window.

    The demand curve spans the whole simulation window (e.g. 3 hours). The input
    ``peak_hour_ratio`` is defined for the single busiest hour, so we measure what
    fraction of the curve falls into the busiest 60 minutes and use it to rescale
    the total. This avoids the previous assumption that every hour stays at peak.
    """
    steps_per_hour = max(1, round(60 / dt_min))
    if len(weights) <= steps_per_hour:
        return sum(weights)
    best = 0.0
    for start in range(0, len(weights) - steps_per_hour + 1):
        window = sum(weights[start : start + steps_per_hour])
        if window > best:
            best = window
    return best


def get_supply_factor(airport_code: str, mode: str) -> float:
    default_factor = GENERATOR_CONFIG["supply_factor"].get(mode, 1.0)
    overrides = GENERATOR_CONFIG["airport_supply_factor_override"].get(airport_code, {})
    return overrides.get(mode, default_factor)


def generate_rows(model_inputs: dict) -> list[dict]:
    assumptions = model_inputs["assumptions"]
    dt_min = int(assumptions["time"]["dt_min"])
    simulation_hours = int(GENERATOR_CONFIG["simulation_hours"])
    steps = simulation_hours * 60 // dt_min

    weights = gaussian_weights(
        steps=steps,
        dt_min=dt_min,
        center_min=GENERATOR_CONFIG["peak_center_min"],
        sigma_min=GENERATOR_CONFIG["peak_sigma_min"],
    )
    # Fraction of the whole-window demand that falls in the busiest 60 minutes.
    # Used to make the busiest simulated hour equal the defined peak-hour demand.
    peak_window_weight = busiest_hour_weight(weights, dt_min)

    arrival_ratio = float(assumptions["arrival_ratio"])
    vehicle_occupancy = assumptions["vehicle_occupancy"]
    peak_scenarios = assumptions["peak_hour_ratio_scenarios"]
    mode_share_scenarios = assumptions["mode_share_scenarios"]

    rows = []
    for airport_code, airport in model_inputs["airports"].items():
        daily_passengers = float(airport["core"]["daily_passengers"])
        daily_movements = float(airport["core"]["daily_movements"])
        passengers_per_movement = float(airport["core"]["passengers_per_movement"])

        for peak_scenario, peak_hour_ratio in peak_scenarios.items():
            # peak_hour_ratio is the share of daily arrival passengers in ONE busiest hour.
            # The whole simulation window total is back-solved from that definition so
            # that the busiest 60 minutes of the curve match the defined peak-hour demand.
            peak_hour_arrival_passengers = (
                daily_passengers * arrival_ratio * float(peak_hour_ratio)
            )
            window_total_arrival_passengers = (
                peak_hour_arrival_passengers / peak_window_weight
                if peak_window_weight > 0
                else peak_hour_arrival_passengers
            )

            for mode_scenario, mode_shares in mode_share_scenarios.items():
                for step in range(steps):
                    time_min = step * dt_min
                    total_arrival_passengers = window_total_arrival_passengers * weights[step]

                    row = {
                        "airport_code": airport_code,
                        "airport_name": airport["name"],
                        "peak_scenario": peak_scenario,
                        "mode_scenario": mode_scenario,
                        "step": step,
                        "time_min": time_min,
                        "dt_min": dt_min,
                        "daily_passengers": round(daily_passengers, 4),
                        "daily_movements": round(daily_movements, 4),
                        "passengers_per_movement": round(passengers_per_movement, 4),
                        "peak_hour_ratio": float(peak_hour_ratio),
                        "arrival_ratio": arrival_ratio,
                        "curve_weight": round(weights[step], 8),
                        "total_arrival_passengers": round(total_arrival_passengers, 4),
                    }

                    vehicle_arrival_total = 0.0
                    vehicle_demand_total = 0.0
                    for mode in ALL_MODES:
                        share = float(mode_shares.get(mode, 0.0))
                        passengers = total_arrival_passengers * share
                        row[f"{mode}_share"] = share
                        row[f"{mode}_passengers"] = round(passengers, 4)

                        if mode in VEHICLE_MODES:
                            occupancy = float(vehicle_occupancy[mode])
                            vehicle_demand = passengers / occupancy if occupancy > 0 else 0.0
                            supply_factor = get_supply_factor(airport_code, mode)
                            vehicle_arrival = vehicle_demand * supply_factor

                            row[f"{mode}_vehicle_occupancy"] = occupancy
                            row[f"{mode}_vehicle_demand"] = round(vehicle_demand, 4)
                            row[f"{mode}_supply_factor"] = round(supply_factor, 4)
                            row[f"{mode}_vehicle_arrival"] = round(vehicle_arrival, 4)

                            vehicle_demand_total += vehicle_demand
                            vehicle_arrival_total += vehicle_arrival

                    row["vehicle_demand_total"] = round(vehicle_demand_total, 4)
                    row["vehicle_arrival_total"] = round(vehicle_arrival_total, 4)
                    rows.append(row)

    return rows


def write_csv(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No demand rows generated")

    preferred_fields = [
        "airport_code",
        "airport_name",
        "peak_scenario",
        "mode_scenario",
        "step",
        "time_min",
        "dt_min",
        "daily_passengers",
        "daily_movements",
        "passengers_per_movement",
        "peak_hour_ratio",
        "arrival_ratio",
        "curve_weight",
        "total_arrival_passengers",
    ]

    mode_fields = []
    for mode in ALL_MODES:
        mode_fields.extend([f"{mode}_share", f"{mode}_passengers"])
        if mode in VEHICLE_MODES:
            mode_fields.extend(
                [
                    f"{mode}_vehicle_occupancy",
                    f"{mode}_vehicle_demand",
                    f"{mode}_supply_factor",
                    f"{mode}_vehicle_arrival",
                ]
            )

    tail_fields = ["vehicle_demand_total", "vehicle_arrival_total"]
    fieldnames = preferred_fields + mode_fields + tail_fields

    with CSV_OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(rows: list[dict]) -> None:
    payload = {
        "metadata": {
            "source": str(INPUT_PATH),
            "simulation_hours": GENERATOR_CONFIG["simulation_hours"],
            "peak_curve": "normalized_gaussian",
            "peak_center_min": GENERATOR_CONFIG["peak_center_min"],
            "peak_sigma_min": GENERATOR_CONFIG["peak_sigma_min"],
        },
        "rows": rows,
    }
    with JSON_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def print_summary(rows: list[dict]) -> None:
    groups: dict[tuple[str, str, str], dict[str, float]] = {}
    for row in rows:
        key = (row["airport_code"], row["peak_scenario"], row["mode_scenario"])
        if key not in groups:
            groups[key] = {
                "total_arrival_passengers": 0.0,
                "vehicle_demand_total": 0.0,
                "vehicle_arrival_total": 0.0,
            }
        groups[key]["total_arrival_passengers"] += float(row["total_arrival_passengers"])
        groups[key]["vehicle_demand_total"] += float(row["vehicle_demand_total"])
        groups[key]["vehicle_arrival_total"] += float(row["vehicle_arrival_total"])

    print(f"Generated {len(rows)} demand rows")
    print(f"Wrote {CSV_OUTPUT_PATH}")
    print(f"Wrote {JSON_OUTPUT_PATH}")
    print("Summary by airport/peak/mode scenario:")
    for key, values in sorted(groups.items()):
        airport_code, peak_scenario, mode_scenario = key
        print(
            f"  {airport_code} | {peak_scenario} | {mode_scenario}: "
            f"passengers={values['total_arrival_passengers']:.1f}, "
            f"vehicle_demand={values['vehicle_demand_total']:.1f}, "
            f"vehicle_arrival={values['vehicle_arrival_total']:.1f}"
        )


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_PATH}")

    model_inputs = load_inputs()
    rows = generate_rows(model_inputs)
    OUT_DIR.mkdir(exist_ok=True)
    write_csv(rows)
    write_json(rows)
    print_summary(rows)


if __name__ == "__main__":
    main()
