"""
05_mpc_optimizer.py

Rolling-horizon MPC optimizer for airport traffic-center dispatch simulation.

Positioning:
  - Dispatch method B: rolling-horizon MPC dispatch.
  - It is parallel to the baseline and QUBO-inspired dispatch methods.

Inputs:
  - outputs/01_model_inputs.json
  - outputs/02_demand_timeseries.csv
  - 03_state.py

Outputs when executed:
  - outputs/05_mpc_states.csv
  - outputs/05_mpc_states.json
  - outputs/05_mpc_summary.csv

This MPC version uses a finite candidate-action set instead of a numeric solver.
At every 5-minute step, it predicts the next H steps, evaluates each candidate
action by a multi-objective cost, executes only the best current action, then
rolls forward. It starts from the same demand and initial-state inputs as the
rule-based dispatcher, so both methods can be compared fairly.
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
STATE_MODULE_PATH = BASE_DIR / "03_state.py"

MPC_OUTPUT_PATH = OUT_DIR / "05_mpc_states.csv"
MPC_JSON_OUTPUT_PATH = OUT_DIR / "05_mpc_states.json"
SUMMARY_OUTPUT_PATH = OUT_DIR / "05_mpc_summary.csv"

VEHICLE_MODES = ["taxi", "online", "private", "bus"]
# Private cars use the curb, not the berth pool, so the pool is shared only by
# taxi / online / bus. Private throughput is controlled through road metering
# (release_factor) and passenger guidance, never by berth allocation.
BERTH_POOL_MODES = ["taxi", "online", "bus"]
LARGE_WAIT_MIN = 9999.0


MPC_CONFIG = {
    "horizon_steps": 6,
    "candidate_pools": {
        "pudong": {
            "total": 54,
            "min": {"taxi": 12, "online": 18, "bus": 2},
            "max": {"taxi": 34, "online": 40, "bus": 6},
        },
        "xiaoshan": {
            "total": 32,
            "min": {"taxi": 8, "online": 6, "bus": 1},
            "max": {"taxi": 22, "online": 18, "bus": 4},
        },
    },
    "default_release": {"taxi": 1.0, "online": 1.0, "private": 1.0, "bus": 1.0},
    "cost_weights": {
        "passenger_queue": 1.20,
        "vehicle_queue": 0.35,
        "passenger_wait": 0.35,
        "driver_wait": 0.15,
        "road_congestion": 800.0,
        "fairness": 0.04,
        "guidance_penalty": 20.0,
        "storage_overflow": 5.0,
        "served_passenger_reward": 0.85,
        "served_vehicle_reward": 0.45,
    },
    "road_safe_saturation": 0.75,
}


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


def normalize_berths(airport_code: str, proposed: dict[str, float]) -> dict[str, float]:
    pool = MPC_CONFIG["candidate_pools"][airport_code]
    min_b = pool["min"]
    max_b = pool["max"]
    total = int(pool["total"])

    berths = {
        mode: max(float(min_b[mode]), min(float(max_b[mode]), float(proposed.get(mode, 0))))
        for mode in BERTH_POOL_MODES
    }

    while round(sum(berths.values())) > total:
        candidates = [mode for mode in BERTH_POOL_MODES if berths[mode] > min_b[mode]]
        if not candidates:
            break
        mode = max(candidates, key=lambda item: berths[item] - min_b[item])
        berths[mode] -= 1

    while round(sum(berths.values())) < total:
        candidates = [mode for mode in BERTH_POOL_MODES if berths[mode] < max_b[mode]]
        if not candidates:
            break
        mode = min(candidates, key=lambda item: berths[item] / max_b[item])
        berths[mode] += 1

    result = {mode: float(round(berths[mode])) for mode in BERTH_POOL_MODES}
    result["private"] = 0.0  # private uses the curb, not berths
    return result


def queue_pressure(state: dict[str, Any], mode: str) -> float:
    passenger_queue = float(state["passenger_queue"][mode])
    vehicle_queue = float(state["vehicle_queue"][mode])
    occupancy = float(state["vehicle_occupancy"][mode])
    service_capacity = max(1.0, float(state["service_capacity_vehicle"][mode]))
    passenger_vehicle_equiv = passenger_queue / max(occupancy, 1.0)
    return passenger_vehicle_equiv + 0.35 * vehicle_queue + 0.60 * max(0.0, passenger_vehicle_equiv - service_capacity)


def adaptive_berths(state: dict[str, Any], focus_mode: str | None = None, private_penalty: float = 1.0) -> dict[str, float]:
    airport_code = state["airport_code"]
    pool = MPC_CONFIG["candidate_pools"][airport_code]
    berths = {mode: float(pool["min"][mode]) for mode in BERTH_POOL_MODES}
    remaining = int(pool["total"] - sum(berths.values()))

    for _ in range(max(0, remaining)):
        candidates = [mode for mode in BERTH_POOL_MODES if berths[mode] < pool["max"][mode]]
        if not candidates:
            break

        def score(mode: str) -> float:
            value = queue_pressure(state, mode) / max(1.0, berths[mode])
            if mode == focus_mode:
                value *= 1.50
            if mode == "bus":
                value *= 1.15
            return value

        best = max(candidates, key=score)
        berths[best] += 1

    return normalize_berths(airport_code, berths)


def build_candidate_actions(airport_code: str, base_berths: dict[str, float], state: dict[str, Any]) -> list[dict[str, Any]]:
    base = normalize_berths(airport_code, base_berths)
    most_queued_mode = max(VEHICLE_MODES, key=lambda mode: queue_pressure(state, mode))
    adaptive = adaptive_berths(state)
    adaptive_focus = adaptive_berths(state, focus_mode=most_queued_mode)
    adaptive_road = adaptive_berths(state, private_penalty=0.35)
    actions = [
        {
            "name": "balanced",
            "berths": base,
            "release_factor": dict(MPC_CONFIG["default_release"]),
            "metro_shift": 0.00,
            "bus_shift": 0.00,
        },
        {
            # Pure queue-clearing: do NOT throttle private, push every berth-pool
            # mode above nominal, allocate berths by queue pressure, no guidance.
            # This is the lever for serving passengers fastest when the road is
            # not the binding constraint.
            "name": "clear_queue",
            "berths": adaptive,
            "release_factor": {"taxi": 1.15, "online": 1.15, "private": 1.00, "bus": 1.15},
            "metro_shift": 0.00,
            "bus_shift": 0.00,
        },
        {
            "name": "queue_adaptive",
            "berths": adaptive,
            "release_factor": {"taxi": 1.08, "online": 1.08, "private": 0.90, "bus": 1.10},
            "metro_shift": 0.01,
            "bus_shift": 0.00,
        },
        {
            "name": f"focus_{most_queued_mode}",
            "berths": adaptive_focus,
            "release_factor": {
                "taxi": 1.12 if most_queued_mode == "taxi" else 1.02,
                "online": 1.12 if most_queued_mode == "online" else 1.02,
                "private": 0.95 if most_queued_mode == "private" else 0.80,
                "bus": 1.20 if most_queued_mode == "bus" else 1.05,
            },
            "metro_shift": 0.02,
            "bus_shift": 0.01,
        },
        {
            "name": "adaptive_road_control",
            "berths": adaptive_road,
            "release_factor": {"taxi": 1.08, "online": 1.00, "private": 0.50, "bus": 1.20},
            "metro_shift": 0.07,
            "bus_shift": 0.04,
        },
        {
            "name": "taxi_priority",
            "berths": normalize_berths(
                airport_code,
                {**base, "taxi": base["taxi"] + 6, "private": base["private"] - 4, "online": base["online"] - 2},
            ),
            "release_factor": {"taxi": 1.10, "online": 1.0, "private": 0.90, "bus": 1.0},
            "metro_shift": 0.02,
            "bus_shift": 0.00,
        },
        {
            "name": "online_priority",
            "berths": normalize_berths(
                airport_code,
                {**base, "online": base["online"] + 6, "private": base["private"] - 4, "taxi": base["taxi"] - 2},
            ),
            "release_factor": {"taxi": 0.95, "online": 1.10, "private": 0.90, "bus": 1.0},
            "metro_shift": 0.02,
            "bus_shift": 0.00,
        },
        {
            "name": "public_guidance",
            "berths": normalize_berths(
                airport_code,
                {**base, "bus": base["bus"] + 2, "private": base["private"] - 3, "online": base["online"] - 1},
            ),
            "release_factor": {"taxi": 1.0, "online": 0.95, "private": 0.75, "bus": 1.20},
            "metro_shift": 0.06,
            "bus_shift": 0.03,
        },
        {
            "name": "congestion_control",
            "berths": normalize_berths(
                airport_code,
                {**base, "taxi": base["taxi"] + 3, "bus": base["bus"] + 2, "private": base["private"] - 6, "online": base["online"] + 1},
            ),
            "release_factor": {"taxi": 1.0, "online": 0.85, "private": 0.45, "bus": 1.25},
            "metro_shift": 0.08,
            "bus_shift": 0.04,
        },
        {
            "name": "vehicle_fairness",
            "berths": normalize_berths(
                airport_code,
                {**base, "taxi": base["taxi"] + 3, "online": base["online"] + 3, "private": base["private"] - 6},
            ),
            "release_factor": {"taxi": 1.05, "online": 1.05, "private": 0.70, "bus": 1.0},
            "metro_shift": 0.04,
            "bus_shift": 0.02,
        },
    ]
    return actions


def apply_guidance(demand_row: dict[str, str], action: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    passengers = {mode: to_float(demand_row.get(f"{mode}_passengers")) for mode in VEHICLE_MODES}
    metro_shift = float(action.get("metro_shift", 0.0))
    bus_shift = float(action.get("bus_shift", 0.0))
    total_shift = min(0.20, metro_shift + bus_shift)

    if total_shift <= 0:
        return passengers, {"shifted_to_metro_passengers": 0.0, "shifted_to_bus_passengers": 0.0}

    source_modes = ["private", "online", "taxi"]
    source_total = sum(passengers[mode] for mode in source_modes)
    if source_total <= 0:
        return passengers, {"shifted_to_metro_passengers": 0.0, "shifted_to_bus_passengers": 0.0}

    shifted_total = source_total * total_shift
    for mode in source_modes:
        share = passengers[mode] / source_total
        passengers[mode] = max(0.0, passengers[mode] - shifted_total * share)
    passengers["bus"] += source_total * bus_shift

    return passengers, {
        "shifted_to_metro_passengers": source_total * metro_shift,
        "shifted_to_bus_passengers": source_total * bus_shift,
    }


def simulate_mode(state: dict[str, Any], mode: str, passenger_arrival: float, vehicle_arrival: float, action: dict[str, Any], state_module) -> dict[str, float]:
    dt_min = float(state["dt_min"])
    occupancy = float(state["vehicle_occupancy"][mode])
    berths = float(action["berths"][mode])
    service_time = float(state["service_time_min"][mode])
    release_factor = float(action["release_factor"].get(mode, 1.0))

    passenger_queue_before = float(state["passenger_queue"][mode])
    vehicle_queue_before = float(state["vehicle_queue"][mode])
    passenger_available = passenger_queue_before + passenger_arrival
    vehicle_available = vehicle_queue_before + vehicle_arrival

    storage_capacity = float(state["storage_capacity"][mode])
    storage_overflow = max(0.0, vehicle_available - storage_capacity)
    vehicle_available_capped = min(vehicle_available, storage_capacity)

    service_capacity_vehicle = state_module.mode_service_capacity(state, mode, berths)
    release_capacity_vehicle = service_capacity_vehicle * release_factor
    passenger_limited_vehicle = passenger_available / occupancy if occupancy > 0 else 0.0
    # Service intent at the berth/curb (before the road-capacity hard cap applied
    # in simulate_step). release_factor stays a soft metering lever, independent
    # of the downstream road ration.
    service_intent = min(vehicle_available_capped, release_capacity_vehicle, passenger_limited_vehicle)
    served_passenger = service_intent * occupancy

    passenger_queue_after = max(0.0, passenger_available - served_passenger)
    vehicle_queue_after = max(0.0, vehicle_available_capped - service_intent)
    passenger_wait_min = estimate_wait_min(passenger_queue_after, served_passenger, dt_min)
    driver_wait_min = estimate_wait_min(vehicle_queue_after, service_intent, dt_min)

    state["passenger_queue"][mode] = passenger_queue_after
    state["vehicle_queue"][mode] = vehicle_queue_after
    state["berths"][mode] = berths
    state["service_capacity_vehicle"][mode] = service_capacity_vehicle

    return {
        "passenger_arrival": passenger_arrival,
        "vehicle_arrival": vehicle_arrival,
        "passenger_queue_before": passenger_queue_before,
        "vehicle_queue_before": vehicle_queue_before,
        "storage_overflow": storage_overflow,
        "berths": berths,
        "service_capacity_vehicle": service_capacity_vehicle,
        "release_factor": release_factor,
        "release_capacity_vehicle": release_capacity_vehicle,
        "served_vehicle": service_intent,
        "served_passenger": served_passenger,
        "passenger_queue_after": passenger_queue_after,
        "vehicle_queue_after": vehicle_queue_after,
        "passenger_wait_min": passenger_wait_min,
        "driver_wait_min": driver_wait_min,
    }


def simulate_step(state: dict[str, Any], demand_row: dict[str, str], action: dict[str, Any], state_module) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    passenger_arrivals, guidance = apply_guidance(demand_row, action)
    mode_results: dict[str, dict[str, float]] = {}
    desired: dict[str, float] = {}

    for mode in VEHICLE_MODES:
        vehicle_arrival = to_float(demand_row.get(f"{mode}_vehicle_arrival"))
        result = simulate_mode(state, mode, passenger_arrivals[mode], vehicle_arrival, action, state_module)
        mode_results[mode] = result
        desired[mode] = result["served_vehicle"]

    # Hard road-capacity ration: loaded vehicles (service intent + carried-over
    # road_queue) compete for capacity_per_step; overflow waits in road_queue and
    # is released first next step. Shared by MPC look-ahead (via copy_state) and
    # actual execution, so prediction and realisation use the same road physics.
    ration_result = state_module.ration_road_capacity(
        desired, state["road_queue"], state["road"]["capacity_per_step"]
    )
    state["road_queue"] = ration_result["road_queue"]
    dispatched = ration_result["dispatched"]
    road_flow = ration_result["road_flow"]

    # served_vehicle is the road-dispatched count (what actually reaches the road);
    # service_intent_vehicle keeps the pre-ration berth output for diagnostics.
    for mode in VEHICLE_MODES:
        mode_results[mode]["service_intent_vehicle"] = mode_results[mode]["served_vehicle"]
        mode_results[mode]["served_vehicle"] = dispatched[mode]
        mode_results[mode]["road_queue"] = state["road_queue"][mode]

    state_module.update_road_state(state, road_flow, ration_result["demand_saturation"])

    total_passenger_arrival = sum(result["passenger_arrival"] for result in mode_results.values())
    total_vehicle_arrival = sum(result["vehicle_arrival"] for result in mode_results.values())
    total_served_passenger = sum(result["served_passenger"] for result in mode_results.values())
    total_served_vehicle = road_flow

    state["metrics"]["total_passenger_arrival"] += total_passenger_arrival
    state["metrics"]["total_vehicle_arrival"] += total_vehicle_arrival
    state["metrics"]["total_served_passenger"] += total_served_passenger
    state["metrics"]["total_served_vehicle"] += total_served_vehicle
    state["metrics"]["max_passenger_queue"] = max(state["metrics"]["max_passenger_queue"], max(state["passenger_queue"].values()))
    state["metrics"]["max_vehicle_queue"] = max(state["metrics"]["max_vehicle_queue"], max(state["vehicle_queue"].values()))

    step_metrics = {
        "total_passenger_arrival": total_passenger_arrival,
        "total_vehicle_arrival": total_vehicle_arrival,
        "total_served_passenger": total_served_passenger,
        "total_served_vehicle": total_served_vehicle,
        "road_flow": road_flow,
        "road_demand_saturation": ration_result["demand_saturation"],
        "road_ration": ration_result["ration"],
        "metro_shift_passengers": guidance["shifted_to_metro_passengers"],
        "bus_shift_passengers": guidance["shifted_to_bus_passengers"],
    }
    return mode_results, step_metrics


def step_cost(state: dict[str, Any], mode_results: dict[str, dict[str, float]], action: dict[str, Any]) -> float:
    weights = MPC_CONFIG["cost_weights"]
    passenger_queue = sum(float(state["passenger_queue"][mode]) for mode in VEHICLE_MODES)
    vehicle_queue = sum(float(state["vehicle_queue"][mode]) for mode in VEHICLE_MODES)
    passenger_wait = sum(min(result["passenger_wait_min"], LARGE_WAIT_MIN) for result in mode_results.values())
    driver_waits = [min(result["driver_wait_min"], LARGE_WAIT_MIN) for result in mode_results.values()]
    driver_wait = sum(driver_waits)
    avg_driver_wait = driver_wait / len(driver_waits) if driver_waits else 0.0
    fairness = sum((value - avg_driver_wait) ** 2 for value in driver_waits)
    storage_overflow = sum(result["storage_overflow"] for result in mode_results.values())
    served_passenger = sum(result["served_passenger"] for result in mode_results.values())
    served_vehicle = sum(result["served_vehicle"] for result in mode_results.values())

    saturation = float(state["road"]["saturation"])
    # The traffic centre controls congestion mainly by metering private cars and
    # guiding passengers to metro/bus, NOT by throttling taxi/online service.
    # So penalize private road occupancy (a controllable lever) plus a mild term
    # on total oversaturation, instead of penalizing all served flow. This keeps
    # the optimizer free to clear passenger queues with taxi/online/bus.
    capacity = max(1.0, float(state["road"]["capacity_per_step"]))
    private_road_share = float(mode_results["private"]["served_vehicle"]) / capacity
    private_penalty = max(0.0, private_road_share - 0.30) ** 2
    oversat_penalty = max(0.0, saturation - 1.0) ** 2
    road_penalty = private_penalty + 0.25 * oversat_penalty
    guidance_penalty = float(action.get("metro_shift", 0.0)) + float(action.get("bus_shift", 0.0))

    return (
        weights["passenger_queue"] * passenger_queue
        + weights["vehicle_queue"] * vehicle_queue
        + weights["passenger_wait"] * passenger_wait
        + weights["driver_wait"] * driver_wait
        + weights["road_congestion"] * road_penalty
        + weights["fairness"] * fairness
        + weights["guidance_penalty"] * guidance_penalty
        + weights["storage_overflow"] * storage_overflow
        - weights["served_passenger_reward"] * served_passenger
        - weights["served_vehicle_reward"] * served_vehicle
    )


def evaluate_action_over_horizon(state: dict[str, Any], horizon_rows: list[dict[str, str]], action: dict[str, Any], state_module) -> float:
    trial_state = state_module.copy_state(state)
    total_cost = 0.0
    for demand_row in horizon_rows:
        mode_results, _ = simulate_step(trial_state, demand_row, action, state_module)
        total_cost += step_cost(trial_state, mode_results, action)
    return total_cost


def choose_mpc_action(state: dict[str, Any], horizon_rows: list[dict[str, str]], state_module) -> tuple[dict[str, Any], float]:
    candidates = build_candidate_actions(state["airport_code"], state["berths"], state)
    best_action = candidates[0]
    best_cost = float("inf")
    for action in candidates:
        cost = evaluate_action_over_horizon(state, horizon_rows, action, state_module)
        if cost < best_cost:
            best_cost = cost
            best_action = action
    return best_action, best_cost


def simulate_scenario(rows: list[dict[str, str]], state_module, model_inputs: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = sorted(rows, key=lambda item: int(item["step"]))
    first = rows[0]
    airport_code = first["airport_code"]
    peak_scenario = first["peak_scenario"]
    mode_scenario = first["mode_scenario"]
    state = state_module.create_initial_state(airport_code, model_inputs)
    output_rows: list[dict[str, Any]] = []

    horizon_steps = int(MPC_CONFIG["horizon_steps"])
    for index, demand_row in enumerate(rows):
        step = int(demand_row["step"])
        time_min = to_float(demand_row["time_min"])
        state["step"] = step
        state["time_min"] = time_min

        horizon_rows = rows[index : index + horizon_steps]
        action, predicted_cost = choose_mpc_action(state, horizon_rows, state_module)
        mode_results, step_metrics = simulate_step(state, demand_row, action, state_module)

        actual_cost = step_cost(state, mode_results, action)
        for mode, result in mode_results.items():
            output_rows.append(
                {
                    "airport_code": airport_code,
                    "airport_name": state["airport_name"],
                    "peak_scenario": peak_scenario,
                    "mode_scenario": mode_scenario,
                    "step": step,
                    "time_min": time_min,
                    "dt_min": state["dt_min"],
                    "mode": mode,
                    "mpc_action": action["name"],
                    "predicted_horizon_cost": round(predicted_cost, 4),
                    "actual_step_cost": round(actual_cost, 4),
                    "passenger_arrival_after_guidance": round(result["passenger_arrival"], 4),
                    "vehicle_arrival": round(result["vehicle_arrival"], 4),
                    "metro_shift_passengers": round(step_metrics["metro_shift_passengers"], 4),
                    "bus_shift_passengers": round(step_metrics["bus_shift_passengers"], 4),
                    "passenger_queue_before": round(result["passenger_queue_before"], 4),
                    "vehicle_queue_before": round(result["vehicle_queue_before"], 4),
                    "storage_overflow": round(result["storage_overflow"], 4),
                    "berths": round(result["berths"], 4),
                    "service_capacity_vehicle": round(result["service_capacity_vehicle"], 4),
                    "release_factor": round(result["release_factor"], 4),
                    "release_capacity_vehicle": round(result["release_capacity_vehicle"], 4),
                    "service_intent_vehicle": round(result.get("service_intent_vehicle", result["served_vehicle"]), 4),
                    "served_vehicle": round(result["served_vehicle"], 4),
                    "road_queue": round(result.get("road_queue", 0.0), 4),
                    "served_passenger": round(result["served_passenger"], 4),
                    "passenger_queue_after": round(result["passenger_queue_after"], 4),
                    "vehicle_queue_after": round(result["vehicle_queue_after"], 4),
                    "passenger_wait_min": round(result["passenger_wait_min"], 4),
                    "driver_wait_min": round(result["driver_wait_min"], 4),
                    "road_flow": round(step_metrics["road_flow"], 4),
                    "road_capacity_per_step": round(state["road"]["capacity_per_step"], 4),
                    "road_saturation": round(state["road"]["saturation"], 4),
                    "road_demand_saturation": round(state["road"]["demand_saturation"], 4),
                    "road_ration": round(step_metrics.get("road_ration", 1.0), 4),
                    "congestion_level": state["road"]["level"],
                }
            )

    return output_rows, state


def summarize_scenario(rows: list[dict[str, Any]], final_state: dict[str, Any]) -> dict[str, Any]:
    first = rows[0]
    passenger_waits = [to_float(row["passenger_wait_min"]) for row in rows if to_float(row["passenger_wait_min"]) < LARGE_WAIT_MIN]
    driver_waits = [to_float(row["driver_wait_min"]) for row in rows if to_float(row["driver_wait_min"]) < LARGE_WAIT_MIN]
    action_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["mode"] == "taxi":
            action_counts[row["mpc_action"]] += 1
    total_metro_shift = sum(
        to_float(row.get("metro_shift_passengers")) for row in rows if row["mode"] == "taxi"
    )
    total_bus_shift = sum(
        to_float(row.get("bus_shift_passengers")) for row in rows if row["mode"] == "taxi"
    )

    return {
        "airport_code": first["airport_code"],
        "peak_scenario": first["peak_scenario"],
        "mode_scenario": first["mode_scenario"],
        "total_passenger_arrival": round(final_state["metrics"]["total_passenger_arrival"], 4),
        "total_vehicle_arrival": round(final_state["metrics"]["total_vehicle_arrival"], 4),
        "total_served_passenger": round(final_state["metrics"]["total_served_passenger"], 4),
        "total_metro_shift_passengers": round(total_metro_shift, 4),
        "total_bus_shift_passengers": round(total_bus_shift, 4),
        "total_served_vehicle": round(final_state["metrics"]["total_served_vehicle"], 4),
        "final_passenger_queue_total": round(sum(final_state["passenger_queue"].values()), 4),
        "final_vehicle_queue_total": round(sum(final_state["vehicle_queue"].values()), 4),
        "max_passenger_queue": round(final_state["metrics"]["max_passenger_queue"], 4),
        "max_vehicle_queue": round(final_state["metrics"]["max_vehicle_queue"], 4),
        "avg_passenger_wait_min": round(sum(passenger_waits) / len(passenger_waits), 4) if passenger_waits else 0.0,
        "avg_driver_wait_min": round(sum(driver_waits) / len(driver_waits), 4) if driver_waits else 0.0,
        "max_road_saturation": round(final_state["metrics"]["max_road_saturation"], 4),
        "max_road_demand_saturation": round(final_state["metrics"].get("max_road_demand_saturation", 0.0), 4),
        "max_road_queue": round(final_state["metrics"].get("max_road_queue", 0.0), 4),
        "action_counts": json.dumps(dict(action_counts), ensure_ascii=False),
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
            "simulation": "dispatch method B: finite-action rolling-horizon MPC",
            "relation_to_05": "parallel comparison method, does not consume rule-dispatch results",
        },
        "mpc_config": MPC_CONFIG,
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

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for _, rows in sorted(grouped.items()):
        output_rows, final_state = simulate_scenario(rows, state_module, model_inputs)
        all_rows.extend(output_rows)
        summary_rows.append(summarize_scenario(output_rows, final_state))

    OUT_DIR.mkdir(exist_ok=True)
    write_csv(MPC_OUTPUT_PATH, all_rows)
    write_csv(SUMMARY_OUTPUT_PATH, summary_rows)
    write_json(MPC_JSON_OUTPUT_PATH, all_rows, summary_rows)

    print(f"Simulated {len(grouped)} MPC scenarios")
    print(f"Wrote {MPC_OUTPUT_PATH}")
    print(f"Wrote {MPC_JSON_OUTPUT_PATH}")
    print(f"Wrote {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
