"""
04_queue_network.py

Baseline queue-network simulation for airport traffic-center operations.

Inputs:
  - outputs/01_model_inputs.json
  - outputs/02_demand_timeseries.csv
  - 03_state.py

Outputs:
  - outputs/04_queue_states.csv
  - outputs/04_queue_states.json
  - outputs/04_queue_summary.csv

This baseline version uses fixed berths from 03_state.py. Later dispatcher/MPC
modules can replace fixed berths with dynamic actions.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
DEMAND_PATH = OUT_DIR / "02_demand_timeseries.csv"
QUEUE_OUTPUT_PATH = OUT_DIR / "04_queue_states.csv"
QUEUE_JSON_OUTPUT_PATH = OUT_DIR / "04_queue_states.json"
SUMMARY_OUTPUT_PATH = OUT_DIR / "04_queue_summary.csv"
STATE_MODULE_PATH = BASE_DIR / "03_state.py"

VEHICLE_MODES = ["taxi", "online", "private", "bus"]
LARGE_WAIT_MIN = 9999.0


def load_state_module():
    spec = importlib.util.spec_from_file_location("traffic_state", STATE_MODULE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load state module from {STATE_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_demand_rows() -> list[dict[str, str]]:
    with DEMAND_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def scenario_key(row: dict[str, str]) -> tuple[str, str, str]:
    return (row["airport_code"], row["peak_scenario"], row["mode_scenario"])


def estimate_wait_min(queue_after: float, served: float, dt_min: float) -> float:
    if queue_after <= 1e-9:
        return 0.0
    if served <= 1e-9:
        return LARGE_WAIT_MIN
    return queue_after / served * dt_min


def simulate_mode(
    state: dict[str, Any],
    mode: str,
    passenger_arrival: float,
    vehicle_arrival: float,
    state_module,
) -> dict[str, Any]:
    """Berth/curb service stage for one mode (road merge handled separately).

    Computes the service intent under the three terminal-side constraints
    (vehicle supply, berth/curb capacity, passenger demand), boards passengers
    onto those vehicles, and clears them from the passenger/vehicle queues. The
    resulting loaded vehicles do NOT yet count as having reached the road; the
    road-capacity hard ration is applied afterwards in ``simulate_scenario`` via
    ``state_module.ration_road_capacity``.
    """
    dt_min = float(state["dt_min"])
    occupancy = float(state["vehicle_occupancy"][mode])
    berths = float(state["berths"][mode])
    service_time = float(state["service_time_min"][mode])

    passenger_queue_before = float(state["passenger_queue"][mode])
    vehicle_queue_before = float(state["vehicle_queue"][mode])

    passenger_available = passenger_queue_before + passenger_arrival
    vehicle_available = vehicle_queue_before + vehicle_arrival
    storage_capacity = float(state["storage_capacity"][mode])

    storage_overflow = max(0.0, vehicle_available - storage_capacity)
    vehicle_available_capped = min(vehicle_available, storage_capacity)

    service_capacity_vehicle = state_module.mode_service_capacity(state, mode, berths)
    passenger_limited_vehicle = passenger_available / occupancy if occupancy > 0 else 0.0

    # Service intent = vehicles that secure a berth/curb slot and a passenger this
    # step, before the road-capacity hard cap. These board passengers now.
    service_intent = min(
        vehicle_available_capped,
        service_capacity_vehicle,
        passenger_limited_vehicle,
    )
    served_passenger = service_intent * occupancy

    passenger_queue_after = max(0.0, passenger_available - served_passenger)
    vehicle_queue_after = max(0.0, vehicle_available_capped - service_intent)

    passenger_wait_min = estimate_wait_min(passenger_queue_after, served_passenger, dt_min)
    driver_wait_min = estimate_wait_min(vehicle_queue_after, service_intent, dt_min)

    state["passenger_queue"][mode] = passenger_queue_after
    state["vehicle_queue"][mode] = vehicle_queue_after

    state["metrics"]["total_passenger_arrival"] += passenger_arrival
    state["metrics"]["total_vehicle_arrival"] += vehicle_arrival
    state["metrics"]["total_served_passenger"] += served_passenger
    # total_served_vehicle counts vehicles that actually reach the road, so it is
    # incremented after road rationing in simulate_scenario, not here.
    state["metrics"]["total_passenger_wait_min"] += passenger_wait_min
    state["metrics"]["total_driver_wait_min"] += driver_wait_min
    state["metrics"]["max_passenger_queue"] = max(
        state["metrics"]["max_passenger_queue"], passenger_queue_after
    )
    state["metrics"]["max_vehicle_queue"] = max(
        state["metrics"]["max_vehicle_queue"], vehicle_queue_after
    )

    return {
        "mode": mode,
        "passenger_arrival": passenger_arrival,
        "vehicle_arrival": vehicle_arrival,
        "passenger_queue_before": passenger_queue_before,
        "vehicle_queue_before": vehicle_queue_before,
        "passenger_available": passenger_available,
        "vehicle_available": vehicle_available,
        "storage_capacity": storage_capacity,
        "storage_overflow": storage_overflow,
        "berths": berths,
        "service_time_min": service_time,
        "service_capacity_vehicle": service_capacity_vehicle,
        "served_vehicle": service_intent,
        "served_passenger": served_passenger,
        "passenger_queue_after": passenger_queue_after,
        "vehicle_queue_after": vehicle_queue_after,
        "passenger_wait_min": passenger_wait_min,
        "driver_wait_min": driver_wait_min,
    }


def simulate_scenario(
    rows: list[dict[str, str]],
    state_module,
    model_inputs: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    first = rows[0]
    airport_code = first["airport_code"]
    peak_scenario = first["peak_scenario"]
    mode_scenario = first["mode_scenario"]

    state = state_module.create_initial_state(airport_code, model_inputs)
    output_rows: list[dict[str, Any]] = []

    for demand_row in sorted(rows, key=lambda item: int(item["step"])):
        step = int(demand_row["step"])
        time_min = to_float(demand_row["time_min"])
        state["step"] = step
        state["time_min"] = time_min

        mode_results = []
        desired = {}

        for mode in VEHICLE_MODES:
            passenger_arrival = to_float(demand_row.get(f"{mode}_passengers"))
            vehicle_arrival = to_float(demand_row.get(f"{mode}_vehicle_arrival"))
            result = simulate_mode(state, mode, passenger_arrival, vehicle_arrival, state_module)
            mode_results.append(result)
            desired[mode] = result["served_vehicle"]

        # Hard road-capacity ration: loaded vehicles (this step's service intent
        # plus carried-over road_queue) compete for capacity_per_step. Overflow is
        # held in road_queue and released first next step. road_flow <= capacity,
        # so realised saturation never exceeds 1.
        ration_result = state_module.ration_road_capacity(
            desired, state["road_queue"], state["road"]["capacity_per_step"]
        )
        state["road_queue"] = ration_result["road_queue"]
        dispatched = ration_result["dispatched"]
        road_flow = ration_result["road_flow"]
        state["metrics"]["total_served_vehicle"] += road_flow

        state_module.update_road_state(state, road_flow, ration_result["demand_saturation"])

        for result in mode_results:
            mode = result["mode"]
            output_rows.append(
                {
                    "airport_code": airport_code,
                    "airport_name": state["airport_name"],
                    "peak_scenario": peak_scenario,
                    "mode_scenario": mode_scenario,
                    "step": step,
                    "time_min": time_min,
                    "dt_min": state["dt_min"],
                    "mode": result["mode"],
                    "passenger_arrival": round(result["passenger_arrival"], 4),
                    "vehicle_arrival": round(result["vehicle_arrival"], 4),
                    "passenger_queue_before": round(result["passenger_queue_before"], 4),
                    "vehicle_queue_before": round(result["vehicle_queue_before"], 4),
                    "passenger_available": round(result["passenger_available"], 4),
                    "vehicle_available": round(result["vehicle_available"], 4),
                    "storage_capacity": round(result["storage_capacity"], 4),
                    "storage_overflow": round(result["storage_overflow"], 4),
                    "berths": round(result["berths"], 4),
                    "service_time_min": round(result["service_time_min"], 4),
                    "service_capacity_vehicle": round(result["service_capacity_vehicle"], 4),
                    "service_intent_vehicle": round(result["served_vehicle"], 4),
                    "served_vehicle": round(dispatched[mode], 4),
                    "road_queue": round(state["road_queue"][mode], 4),
                    "served_passenger": round(result["served_passenger"], 4),
                    "passenger_queue_after": round(result["passenger_queue_after"], 4),
                    "vehicle_queue_after": round(result["vehicle_queue_after"], 4),
                    "passenger_wait_min": round(result["passenger_wait_min"], 4),
                    "driver_wait_min": round(result["driver_wait_min"], 4),
                    "road_flow": round(state["road"]["flow"], 4),
                    "road_capacity_per_step": round(state["road"]["capacity_per_step"], 4),
                    "road_saturation": round(state["road"]["saturation"], 4),
                    "road_demand_saturation": round(state["road"]["demand_saturation"], 4),
                    "road_ration": round(ration_result["ration"], 4),
                    "congestion_level": state["road"]["level"],
                }
            )

    return output_rows, state


def summarize_scenario(rows: list[dict[str, Any]], final_state: dict[str, Any]) -> dict[str, Any]:
    key = rows[0]
    mode_count = len(VEHICLE_MODES)
    step_count = len(rows) / mode_count if mode_count else 0

    passenger_wait_values = [
        to_float(row["passenger_wait_min"]) for row in rows if to_float(row["passenger_wait_min"]) < LARGE_WAIT_MIN
    ]
    driver_wait_values = [
        to_float(row["driver_wait_min"]) for row in rows if to_float(row["driver_wait_min"]) < LARGE_WAIT_MIN
    ]

    return {
        "airport_code": key["airport_code"],
        "peak_scenario": key["peak_scenario"],
        "mode_scenario": key["mode_scenario"],
        "steps": int(step_count),
        "total_passenger_arrival": round(final_state["metrics"]["total_passenger_arrival"], 4),
        "total_vehicle_arrival": round(final_state["metrics"]["total_vehicle_arrival"], 4),
        "total_served_passenger": round(final_state["metrics"]["total_served_passenger"], 4),
        "total_served_vehicle": round(final_state["metrics"]["total_served_vehicle"], 4),
        "final_passenger_queue_total": round(sum(final_state["passenger_queue"].values()), 4),
        "final_vehicle_queue_total": round(sum(final_state["vehicle_queue"].values()), 4),
        "max_passenger_queue": round(final_state["metrics"]["max_passenger_queue"], 4),
        "max_vehicle_queue": round(final_state["metrics"]["max_vehicle_queue"], 4),
        "avg_passenger_wait_min": round(sum(passenger_wait_values) / len(passenger_wait_values), 4)
        if passenger_wait_values
        else 0.0,
        "avg_driver_wait_min": round(sum(driver_wait_values) / len(driver_wait_values), 4)
        if driver_wait_values
        else 0.0,
        "max_road_saturation": round(final_state["metrics"]["max_road_saturation"], 4),
        "max_road_demand_saturation": round(final_state["metrics"].get("max_road_demand_saturation", 0.0), 4),
        "max_road_queue": round(final_state["metrics"].get("max_road_queue", 0.0), 4),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, rows: list[dict[str, Any]], summary_rows: list[dict[str, Any]]) -> None:
    payload = {
        "metadata": {
            "demand_source": str(DEMAND_PATH),
            "state_module": str(STATE_MODULE_PATH),
            "simulation": "baseline fixed-berth queue network",
        },
        "summary": summary_rows,
        "rows": rows,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    if not DEMAND_PATH.exists():
        raise FileNotFoundError(f"Missing demand file: {DEMAND_PATH}")

    state_module = load_state_module()
    model_inputs = state_module.load_model_inputs()
    demand_rows = read_demand_rows()

    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in demand_rows:
        grouped[scenario_key(row)].append(row)

    all_output_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for _, rows in sorted(grouped.items()):
        output_rows, final_state = simulate_scenario(rows, state_module, model_inputs)
        all_output_rows.extend(output_rows)
        summary_rows.append(summarize_scenario(output_rows, final_state))

    OUT_DIR.mkdir(exist_ok=True)
    write_csv(QUEUE_OUTPUT_PATH, all_output_rows)
    write_csv(SUMMARY_OUTPUT_PATH, summary_rows)
    write_json(QUEUE_JSON_OUTPUT_PATH, all_output_rows, summary_rows)

    print(f"Simulated {len(grouped)} scenarios")
    print(f"Wrote {QUEUE_OUTPUT_PATH}")
    print(f"Wrote {QUEUE_JSON_OUTPUT_PATH}")
    print(f"Wrote {SUMMARY_OUTPUT_PATH}")
    for row in summary_rows:
        print(
            f"{row['airport_code']} | {row['peak_scenario']} | {row['mode_scenario']}: "
            f"served_p={row['total_served_passenger']}, "
            f"final_pq={row['final_passenger_queue_total']}, "
            f"final_vq={row['final_vehicle_queue_total']}, "
            f"max_sat={row['max_road_saturation']}"
        )


if __name__ == "__main__":
    main()
