"""
06_qubo_solver.py

QUBO-inspired heuristic solver for airport traffic-center dispatch.

Positioning:
  - Dispatch method C: QUBO-inspired simulated annealing dispatch.
  - It is parallel to the baseline and MPC dispatch methods.
  - It does not consume results from 04 or 05.

Inputs:
  - outputs/01_model_inputs.json
  - outputs/02_demand_timeseries.csv
  - 03_state.py

Outputs when executed:
  - outputs/06_qubo_states.csv
  - outputs/06_qubo_states.json
  - outputs/06_qubo_summary.csv

The current implementation does not require a quantum computer. It maps the
dispatch decision to a discrete binary-style search space and uses simulated
annealing as a quantum-inspired heuristic solver.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
DEMAND_PATH = OUT_DIR / "02_demand_timeseries.csv"
STATE_MODULE_PATH = BASE_DIR / "03_state.py"

QUBO_OUTPUT_PATH = OUT_DIR / "06_qubo_states.csv"
QUBO_JSON_OUTPUT_PATH = OUT_DIR / "06_qubo_states.json"
SUMMARY_OUTPUT_PATH = OUT_DIR / "06_qubo_summary.csv"

VEHICLE_MODES = ["taxi", "online", "private", "bus"]
# 私家车走路边落客(curb)，不占泊位池；泊位池仅 taxi/online/bus 共享。
BERTH_POOL_MODES = ["taxi", "online", "bus"]
LARGE_WAIT_MIN = 9999.0


QUBO_CONFIG = {
    "horizon_steps": 6,
    "random_seed": 20260609,
    "annealing": {
        "iterations": 300,
        "initial_temperature": 1500.0,
        "cooling_rate": 0.97,
        "min_temperature": 0.5,
    },
    "berth_pool": {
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
    "release_choices": {
        "taxi": [0.95, 1.00, 1.08, 1.15],
        "online": [0.85, 0.95, 1.00, 1.08, 1.15],
        "private": [0.45, 0.60, 0.75, 0.90, 1.00],
        "bus": [1.00, 1.10, 1.20, 1.30],
    },
    "metro_shift_choices": [0.00, 0.02, 0.04, 0.06],
    "bus_shift_choices": [0.00, 0.01, 0.02, 0.03],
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
        "action_complexity": 1.0,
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


def normalize_berths(airport_code: str, berths: dict[str, float]) -> dict[str, float]:
    pool = QUBO_CONFIG["berth_pool"][airport_code]
    min_b = pool["min"]
    max_b = pool["max"]
    total = int(pool["total"])

    result = {
        mode: max(float(min_b[mode]), min(float(max_b[mode]), float(round(berths.get(mode, 0)))))
        for mode in BERTH_POOL_MODES
    }

    while sum(result.values()) > total:
        candidates = [mode for mode in BERTH_POOL_MODES if result[mode] > min_b[mode]]
        if not candidates:
            break
        mode = max(candidates, key=lambda item: result[item] - min_b[item])
        result[mode] -= 1

    while sum(result.values()) < total:
        candidates = [mode for mode in BERTH_POOL_MODES if result[mode] < max_b[mode]]
        if not candidates:
            break
        mode = min(candidates, key=lambda item: result[item] / max_b[item])
        result[mode] += 1

    out = {mode: float(result[mode]) for mode in BERTH_POOL_MODES}
    out["private"] = 0.0  # 私家车走 curb，不占泊位
    return out


def initial_action(state: dict[str, Any]) -> dict[str, Any]:
    airport_code = state["airport_code"]
    return {
        "name": "qubo_sa",
        "berths": normalize_berths(airport_code, state["berths"]),
        "release_factor": {mode: 1.0 for mode in VEHICLE_MODES},
        "metro_shift": 0.0,
        "bus_shift": 0.0,
    }


def random_action(state: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    airport_code = state["airport_code"]
    pool = QUBO_CONFIG["berth_pool"][airport_code]
    berths = {mode: float(pool["min"][mode]) for mode in BERTH_POOL_MODES}
    remaining = int(pool["total"] - sum(berths.values()))
    for _ in range(remaining):
        candidates = [mode for mode in BERTH_POOL_MODES if berths[mode] < pool["max"][mode]]
        if not candidates:
            break
        berths[rng.choice(candidates)] += 1

    return {
        "name": "qubo_sa",
        "berths": normalize_berths(airport_code, berths),
        "release_factor": {
            mode: rng.choice(QUBO_CONFIG["release_choices"][mode]) for mode in VEHICLE_MODES
        },
        "metro_shift": rng.choice(QUBO_CONFIG["metro_shift_choices"]),
        "bus_shift": rng.choice(QUBO_CONFIG["bus_shift_choices"]),
    }


def neighbor_action(action: dict[str, Any], airport_code: str, rng: random.Random) -> dict[str, Any]:
    pool = QUBO_CONFIG["berth_pool"][airport_code]
    new_action = json.loads(json.dumps(action))
    move_type = rng.choice(["berth", "release", "guidance"])

    if move_type == "berth":
        # 仅在泊位池方式之间转移泊位（私家车不占泊位）
        give = rng.choice(BERTH_POOL_MODES)
        take = rng.choice([mode for mode in BERTH_POOL_MODES if mode != give])
        if new_action["berths"][take] > pool["min"][take] and new_action["berths"][give] < pool["max"][give]:
            new_action["berths"][take] -= 1
            new_action["berths"][give] += 1
        new_action["berths"] = normalize_berths(airport_code, new_action["berths"])
    elif move_type == "release":
        mode = rng.choice(VEHICLE_MODES)
        choices = QUBO_CONFIG["release_choices"][mode]
        current = new_action["release_factor"][mode]
        idx = min(range(len(choices)), key=lambda i: abs(choices[i] - current))
        idx = max(0, min(len(choices) - 1, idx + rng.choice([-1, 1])))
        new_action["release_factor"][mode] = choices[idx]
    else:
        if rng.random() < 0.5:
            choices = QUBO_CONFIG["metro_shift_choices"]
            current = new_action["metro_shift"]
            idx = min(range(len(choices)), key=lambda i: abs(choices[i] - current))
            idx = max(0, min(len(choices) - 1, idx + rng.choice([-1, 1])))
            new_action["metro_shift"] = choices[idx]
        else:
            choices = QUBO_CONFIG["bus_shift_choices"]
            current = new_action["bus_shift"]
            idx = min(range(len(choices)), key=lambda i: abs(choices[i] - current))
            idx = max(0, min(len(choices) - 1, idx + rng.choice([-1, 1])))
            new_action["bus_shift"] = choices[idx]

    return new_action


def apply_guidance(demand_row: dict[str, str], action: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    passengers = {mode: to_float(demand_row.get(f"{mode}_passengers")) for mode in VEHICLE_MODES}
    metro_shift = float(action.get("metro_shift", 0.0))
    bus_shift = float(action.get("bus_shift", 0.0))
    total_shift = min(0.18, metro_shift + bus_shift)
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
    release_factor = float(action["release_factor"][mode])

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
    # is released first next step. Shared by QUBO look-ahead (via copy_state) and
    # actual execution, so energy evaluation and realisation use the same physics.
    ration_result = state_module.ration_road_capacity(
        desired, state["road_queue"], state["road"]["capacity_per_step"]
    )
    state["road_queue"] = ration_result["road_queue"]
    dispatched = ration_result["dispatched"]
    road_flow = ration_result["road_flow"]

    for mode in VEHICLE_MODES:
        mode_results[mode]["service_intent_vehicle"] = mode_results[mode]["served_vehicle"]
        mode_results[mode]["served_vehicle"] = dispatched[mode]
        mode_results[mode]["road_queue"] = state["road_queue"][mode]

    state_module.update_road_state(state, road_flow, ration_result["demand_saturation"])
    state["metrics"]["total_passenger_arrival"] += sum(r["passenger_arrival"] for r in mode_results.values())
    state["metrics"]["total_vehicle_arrival"] += sum(r["vehicle_arrival"] for r in mode_results.values())
    state["metrics"]["total_served_passenger"] += sum(r["served_passenger"] for r in mode_results.values())
    state["metrics"]["total_served_vehicle"] += road_flow
    state["metrics"]["max_passenger_queue"] = max(state["metrics"]["max_passenger_queue"], max(state["passenger_queue"].values()))
    state["metrics"]["max_vehicle_queue"] = max(state["metrics"]["max_vehicle_queue"], max(state["vehicle_queue"].values()))

    return mode_results, {
        "road_flow": road_flow,
        "road_demand_saturation": ration_result["demand_saturation"],
        "road_ration": ration_result["ration"],
        "metro_shift_passengers": guidance["shifted_to_metro_passengers"],
        "bus_shift_passengers": guidance["shifted_to_bus_passengers"],
    }


def action_complexity(action: dict[str, Any]) -> float:
    release_deviation = sum(abs(float(action["release_factor"][mode]) - 1.0) for mode in VEHICLE_MODES)
    guidance = float(action["metro_shift"]) + float(action["bus_shift"])
    return release_deviation + guidance


def energy(state: dict[str, Any], mode_results: dict[str, dict[str, float]], action: dict[str, Any]) -> float:
    weights = QUBO_CONFIG["cost_weights"]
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
    road_penalty = max(0.0, float(state["road"]["saturation"]) - QUBO_CONFIG["road_safe_saturation"]) ** 2

    return (
        weights["passenger_queue"] * passenger_queue
        + weights["vehicle_queue"] * vehicle_queue
        + weights["passenger_wait"] * passenger_wait
        + weights["driver_wait"] * driver_wait
        + weights["road_congestion"] * road_penalty
        + weights["fairness"] * fairness
        + weights["storage_overflow"] * storage_overflow
        + weights["guidance_penalty"] * (float(action["metro_shift"]) + float(action["bus_shift"]))
        + weights["action_complexity"] * action_complexity(action)
        - weights["served_passenger_reward"] * served_passenger
        - weights["served_vehicle_reward"] * served_vehicle
    )


def horizon_energy(state: dict[str, Any], horizon_rows: list[dict[str, str]], action: dict[str, Any], state_module) -> float:
    trial_state = state_module.copy_state(state)
    total = 0.0
    for demand_row in horizon_rows:
        mode_results, _ = simulate_step(trial_state, demand_row, action, state_module)
        total += energy(trial_state, mode_results, action)
    return total


def solve_action(state: dict[str, Any], horizon_rows: list[dict[str, str]], state_module, rng: random.Random, warm_start: dict[str, Any] | None = None) -> tuple[dict[str, Any], float]:
    airport_code = state["airport_code"]
    annealing = QUBO_CONFIG["annealing"]
    # 温启动：继承上一时间步的解作为初始点（退火在相邻步之间不必从头冷启动），
    # 否则每步都从均匀解重新搜索，36 步 × 有限迭代很难收敛。
    if warm_start is not None:
        current = json.loads(json.dumps(warm_start))
        current["berths"] = normalize_berths(airport_code, current["berths"])
    else:
        current = initial_action(state)
    current_cost = horizon_energy(state, horizon_rows, current, state_module)
    best = current
    best_cost = current_cost
    temperature = float(annealing["initial_temperature"])

    # Seed the search with one random action to avoid staying at the current state.
    random_candidate = random_action(state, rng)
    random_cost = horizon_energy(state, horizon_rows, random_candidate, state_module)
    if random_cost < current_cost:
        current = random_candidate
        current_cost = random_cost
        best = random_candidate
        best_cost = random_cost

    for _ in range(int(annealing["iterations"])):
        candidate = neighbor_action(current, airport_code, rng)
        candidate_cost = horizon_energy(state, horizon_rows, candidate, state_module)
        delta = candidate_cost - current_cost
        accept = delta <= 0 or rng.random() < math.exp(-delta / max(temperature, 1e-9))
        if accept:
            current = candidate
            current_cost = candidate_cost
        if candidate_cost < best_cost:
            best = candidate
            best_cost = candidate_cost
        temperature = max(float(annealing["min_temperature"]), temperature * float(annealing["cooling_rate"]))

    return best, best_cost


def action_signature(action: dict[str, Any]) -> str:
    berths = "/".join(f"{mode}:{int(action['berths'][mode])}" for mode in VEHICLE_MODES)
    releases = "/".join(f"{mode}:{action['release_factor'][mode]:.2f}" for mode in VEHICLE_MODES)
    return f"B[{berths}] R[{releases}] M:{action['metro_shift']:.2f} Bus:{action['bus_shift']:.2f}"


def simulate_scenario(rows: list[dict[str, str]], state_module, model_inputs: dict[str, Any], rng: random.Random) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = sorted(rows, key=lambda item: int(item["step"]))
    first = rows[0]
    airport_code = first["airport_code"]
    peak_scenario = first["peak_scenario"]
    mode_scenario = first["mode_scenario"]
    state = state_module.create_initial_state(airport_code, model_inputs)
    output_rows: list[dict[str, Any]] = []
    horizon_steps = int(QUBO_CONFIG["horizon_steps"])
    prev_action: dict[str, Any] | None = None

    for index, demand_row in enumerate(rows):
        step = int(demand_row["step"])
        time_min = to_float(demand_row["time_min"])
        state["step"] = step
        state["time_min"] = time_min
        horizon_rows = rows[index : index + horizon_steps]
        action, predicted_energy = solve_action(state, horizon_rows, state_module, rng, warm_start=prev_action)
        prev_action = action
        mode_results, step_metrics = simulate_step(state, demand_row, action, state_module)
        actual_energy = energy(state, mode_results, action)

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
                    "solver": "qubo_simulated_annealing",
                    "action_signature": action_signature(action),
                    "predicted_horizon_energy": round(predicted_energy, 4),
                    "actual_step_energy": round(actual_energy, 4),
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
    signatures: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["mode"] == "taxi":
            signatures[row["action_signature"]] += 1

    top_actions = dict(sorted(signatures.items(), key=lambda item: item[1], reverse=True)[:5])
    return {
        "airport_code": first["airport_code"],
        "peak_scenario": first["peak_scenario"],
        "mode_scenario": first["mode_scenario"],
        "total_passenger_arrival": round(final_state["metrics"]["total_passenger_arrival"], 4),
        "total_vehicle_arrival": round(final_state["metrics"]["total_vehicle_arrival"], 4),
        "total_served_passenger": round(final_state["metrics"]["total_served_passenger"], 4),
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
        "top_action_signatures": json.dumps(top_actions, ensure_ascii=False),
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
            "simulation": "dispatch method C: QUBO-inspired simulated annealing solver",
            "relation_to_05_06": "parallel comparison method, does not consume rule or MPC results",
        },
        "qubo_config": QUBO_CONFIG,
        "summary": summary_rows,
        "rows": rows,
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    if not DEMAND_PATH.exists():
        raise FileNotFoundError(f"Missing demand file: {DEMAND_PATH}")

    rng = random.Random(QUBO_CONFIG["random_seed"])
    state_module = load_state_module()
    model_inputs = state_module.load_model_inputs()
    demand_rows = read_demand_rows()

    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in demand_rows:
        grouped[scenario_key(row)].append(row)

    all_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for _, rows in sorted(grouped.items()):
        output_rows, final_state = simulate_scenario(rows, state_module, model_inputs, rng)
        all_rows.extend(output_rows)
        summary_rows.append(summarize_scenario(output_rows, final_state))

    OUT_DIR.mkdir(exist_ok=True)
    write_csv(QUBO_OUTPUT_PATH, all_rows)
    write_csv(SUMMARY_OUTPUT_PATH, summary_rows)
    write_json(QUBO_JSON_OUTPUT_PATH, all_rows, summary_rows)

    print(f"Simulated {len(grouped)} QUBO-inspired solver scenarios")
    print(f"Wrote {QUBO_OUTPUT_PATH}")
    print(f"Wrote {QUBO_JSON_OUTPUT_PATH}")
    print(f"Wrote {SUMMARY_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
