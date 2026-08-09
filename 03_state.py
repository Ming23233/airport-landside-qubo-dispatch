"""
03_state.py

Define airport traffic-center state containers used by queue simulation,
dispatching rules, and later MPC optimization.

This module does not run queue simulation. It only builds and validates state.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
INPUT_PATH = OUT_DIR / "01_model_inputs.json"
STATE_OUTPUT_PATH = OUT_DIR / "03_initial_states.json"

VEHICLE_MODES = ["taxi", "online", "private", "bus"]

# Private cars do not queue at a small fixed set of berths. They drop passengers
# at the curb in seconds and leave, so their real bottleneck is road capacity and
# parking, not berth count. Therefore the berth pool is shared only by taxi /
# online / bus, while private is handled by a curb-flow model whose throughput is
# limited by demand, parking storage, and road-control release (metering).
BERTH_POOL_MODES = ["taxi", "online", "bus"]
CURB_MODES = ["private"]


DEFAULT_BERTHS = {
    "pudong": {
        "taxi": 20,
        "online": 30,
        "private": 0,
        "bus": 4,
    },
    "xiaoshan": {
        "taxi": 18,
        "online": 12,
        "private": 0,
        "bus": 2,
    },
}

DEFAULT_STORAGE_CAPACITY = {
    "taxi": 1000,
    "online": 1000,
    "private": 3000,
    "bus": 50,
}

DEFAULT_SERVICE_TIME_MIN = {
    "taxi": 3.0,
    "online": 4.0,
    "private": 5.0,
    "bus": 10.0,
}

# Curb drop-off throughput for private cars, in vehicles per step. Private cars
# release passengers at the curb in well under a minute across many curb meters,
# so this is large; the binding limits in practice are road metering (release
# factor) and parking storage, not this capacity.
DEFAULT_CURB_DROPOFF_PER_STEP = {
    "pudong": 600.0,
    "xiaoshan": 400.0,
}

DEFAULT_VEHICLE_OCCUPANCY = {
    "taxi": 1.6,
    "online": 1.8,
    "private": 2.2,
    "bus": 35.0,
}

DEFAULT_ROAD_CAPACITY_SCALE = 8.0
DEFAULT_BUS_STORAGE_CAPACITY = 50


def load_model_inputs(path: Path = INPUT_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_default_berths(airport_code: str, model_inputs: dict[str, Any]) -> dict[str, float]:
    berths = copy.deepcopy(DEFAULT_BERTHS.get(airport_code, DEFAULT_BERTHS["xiaoshan"]))

    airport = model_inputs["airports"][airport_code]
    facilities = airport["supplemental"]["facilities"]

    taxi_berths = facilities.get("taxi_berths")
    if taxi_berths is not None:
        berths["taxi"] = float(taxi_berths)

    online_zones = facilities.get("online_pickup_zones")
    if online_zones is not None and airport_code == "xiaoshan":
        # First-stage assumption: each online pickup zone has 4 effective berths.
        berths["online"] = float(online_zones) * 4

    online_points = facilities.get("online_pickup_points")
    if online_points is not None and airport_code == "pudong":
        # Not all online pickup points can serve simultaneously. Use one third as
        # effective concurrent berths for baseline simulation.
        berths["online"] = min(float(online_points) / 3, berths["online"])

    return {mode: float(berths[mode]) for mode in VEHICLE_MODES}


def get_storage_capacity(airport_code: str, model_inputs: dict[str, Any]) -> dict[str, float]:
    airport = model_inputs["airports"][airport_code]
    facilities = airport["supplemental"]["facilities"]
    storage = facilities.get("vehicle_storage_capacity", {})

    result = copy.deepcopy(DEFAULT_STORAGE_CAPACITY)
    for mode in VEHICLE_MODES:
        value = storage.get(mode)
        if value is not None:
            result[mode] = float(value)

    if result.get("bus") is None:
        result["bus"] = DEFAULT_BUS_STORAGE_CAPACITY

    return {mode: float(result[mode]) for mode in VEHICLE_MODES}


def get_service_time_min(model_inputs: dict[str, Any]) -> dict[str, float]:
    values = model_inputs.get("assumptions", {}).get("service_time_min", {})
    result = copy.deepcopy(DEFAULT_SERVICE_TIME_MIN)
    for mode in VEHICLE_MODES:
        if mode in values:
            result[mode] = float(values[mode])
    return result


def get_vehicle_occupancy(model_inputs: dict[str, Any]) -> dict[str, float]:
    values = model_inputs.get("assumptions", {}).get("vehicle_occupancy", {})
    result = copy.deepcopy(DEFAULT_VEHICLE_OCCUPANCY)
    for mode in VEHICLE_MODES:
        if mode in values:
            result[mode] = float(values[mode])
    return result


def get_road_capacity_per_step(
    airport_code: str,
    model_inputs: dict[str, Any],
    road_capacity_scale: float = DEFAULT_ROAD_CAPACITY_SCALE,
) -> float:
    airport = model_inputs["airports"][airport_code]
    base_capacity = airport["road_topology"].get("estimated_capacity_per_step")
    if base_capacity is None or float(base_capacity) <= 0:
        base_capacity = 20
    return float(base_capacity) * float(road_capacity_scale)


def get_road_thresholds(model_inputs: dict[str, Any]) -> dict[str, float]:
    return {
        "normal": float(model_inputs["assumptions"]["road_thresholds"].get("normal", 0.70)),
        "warning": float(model_inputs["assumptions"]["road_thresholds"].get("warning", 0.90)),
        "safe_control": float(
            model_inputs["assumptions"]["road_thresholds"].get("safe_control", 0.85)
        ),
    }


def classify_congestion(saturation: float, thresholds: dict[str, float]) -> str:
    if saturation < thresholds["normal"]:
        return "normal"
    if saturation < thresholds["warning"]:
        return "warning"
    if saturation < 1.0:
        return "congested"
    return "oversaturated"


def create_initial_state(
    airport_code: str,
    model_inputs: dict[str, Any],
    step: int = 0,
    time_min: float = 0.0,
    road_capacity_scale: float = DEFAULT_ROAD_CAPACITY_SCALE,
) -> dict[str, Any]:
    if airport_code not in model_inputs["airports"]:
        raise KeyError(f"Unknown airport code: {airport_code}")

    airport = model_inputs["airports"][airport_code]
    dt_min = float(model_inputs["assumptions"]["time"]["dt_min"])
    berths = get_default_berths(airport_code, model_inputs)
    storage_capacity = get_storage_capacity(airport_code, model_inputs)
    service_time_min = get_service_time_min(model_inputs)
    vehicle_occupancy = get_vehicle_occupancy(model_inputs)
    road_thresholds = get_road_thresholds(model_inputs)
    road_capacity_per_step = get_road_capacity_per_step(
        airport_code, model_inputs, road_capacity_scale=road_capacity_scale
    )

    service_capacity_vehicle = {
        mode: berths[mode] * dt_min / service_time_min[mode] for mode in VEHICLE_MODES
    }

    curb_dropoff_per_step = float(
        DEFAULT_CURB_DROPOFF_PER_STEP.get(airport_code, DEFAULT_CURB_DROPOFF_PER_STEP["xiaoshan"])
    )

    state = {
        "airport_code": airport_code,
        "airport_name": airport["name"],
        "step": int(step),
        "time_min": float(time_min),
        "dt_min": dt_min,
        "modes": VEHICLE_MODES,
        "berth_pool_modes": list(BERTH_POOL_MODES),
        "curb_modes": list(CURB_MODES),
        "curb_dropoff_per_step": curb_dropoff_per_step,
        "passenger_queue": {mode: 0.0 for mode in VEHICLE_MODES},
        "vehicle_queue": {mode: 0.0 for mode in VEHICLE_MODES},
        # Loaded vehicles that secured a berth/curb slot and a passenger but could
        # not merge onto the access road this step (road capacity is a hard cap).
        # They are released first next step. This makes road capacity a true
        # rationing constraint instead of a lagged soft penalty.
        "road_queue": {mode: 0.0 for mode in VEHICLE_MODES},
        "berths": berths,
        "storage_capacity": storage_capacity,
        "service_time_min": service_time_min,
        "service_capacity_vehicle": service_capacity_vehicle,
        "vehicle_occupancy": vehicle_occupancy,
        "road": {
            "capacity_per_step": road_capacity_per_step,
            "capacity_scale": float(road_capacity_scale),
            "flow": 0.0,
            "saturation": 0.0,
            "demand_saturation": 0.0,
            "level": "normal",
            "thresholds": road_thresholds,
        },
        "metrics": {
            "total_passenger_arrival": 0.0,
            "total_vehicle_arrival": 0.0,
            "total_served_passenger": 0.0,
            "total_served_vehicle": 0.0,
            "total_passenger_wait_min": 0.0,
            "total_driver_wait_min": 0.0,
            "max_passenger_queue": 0.0,
            "max_vehicle_queue": 0.0,
            "max_road_saturation": 0.0,
            "max_road_demand_saturation": 0.0,
            "max_road_queue": 0.0,
        },
    }

    validate_state(state)
    return state


def validate_state(state: dict[str, Any]) -> None:
    missing = [mode for mode in VEHICLE_MODES if mode not in state["passenger_queue"]]
    if missing:
        raise ValueError(f"Passenger queue missing modes: {missing}")

    for section in ["vehicle_queue", "road_queue", "berths", "storage_capacity", "service_time_min"]:
        missing = [mode for mode in VEHICLE_MODES if mode not in state[section]]
        if missing:
            raise ValueError(f"{section} missing modes: {missing}")

    if state["road"]["capacity_per_step"] <= 0:
        raise ValueError("Road capacity per step must be positive")


def copy_state(state: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(state)


def mode_service_capacity(state: dict[str, Any], mode: str, berths: float) -> float:
    """Effective vehicles served per step for a mode, before release metering.

    Berth-pool modes (taxi/online/bus) are limited by ``berths * dt / service_time``.
    Curb modes (private) drop off at the curb and are limited by curb throughput,
    not by a small berth count.
    """
    if mode in state.get("curb_modes", CURB_MODES):
        return float(state.get("curb_dropoff_per_step", 0.0))
    service_time = float(state["service_time_min"][mode])
    dt_min = float(state["dt_min"])
    return berths * dt_min / service_time if service_time > 0 else 0.0


def ration_road_capacity(
    desired: dict[str, float],
    road_queue: dict[str, float],
    capacity_per_step: float,
) -> dict[str, Any]:
    """Hard road-capacity rationing shared by all Q2 dispatch models.

    Loaded vehicles compete for ``capacity_per_step`` road slots this step. Two
    priority tiers, each rationed proportionally across modes (按方式分摊):

      1. Carried-over ``road_queue`` (vehicles that were loaded and ready in a
         previous step but could not merge). They already waited, so they get
         first claim on capacity. This keeps the road queue bounded.
      2. This step's newly loaded ``desired`` vehicles share whatever capacity is
         left after tier 1.

    Vehicles not dispatched stay in ``road_queue`` for next step. The realised
    ``road_flow`` never exceeds capacity, so ``saturation <= 1`` -- a true hard
    cap, not a lagged soft penalty. ``demand_saturation`` keeps the uncapped
    want/capacity ratio (may exceed 1) for over-saturation diagnosis.
    """
    modes = list(desired.keys())
    cap = float(capacity_per_step)

    carried = {mode: max(0.0, float(road_queue.get(mode, 0.0))) for mode in modes}
    fresh = {mode: max(0.0, float(desired.get(mode, 0.0))) for mode in modes}
    total_carried = sum(carried.values())
    total_fresh = sum(fresh.values())

    # Tier 1: carried-over road queue.
    if cap <= 0:
        r1 = 0.0
    elif total_carried <= cap:
        r1 = 1.0
    else:
        r1 = cap / total_carried
    dispatch_carried = {mode: carried[mode] * r1 for mode in modes}
    remaining_cap = max(0.0, cap - sum(dispatch_carried.values()))

    # Tier 2: this step's newly loaded vehicles.
    if remaining_cap <= 0:
        r2 = 0.0
    elif total_fresh <= remaining_cap:
        r2 = 1.0
    else:
        r2 = remaining_cap / total_fresh
    dispatch_fresh = {mode: fresh[mode] * r2 for mode in modes}

    dispatched = {mode: dispatch_carried[mode] + dispatch_fresh[mode] for mode in modes}
    new_road_queue = {
        mode: (carried[mode] - dispatch_carried[mode]) + (fresh[mode] - dispatch_fresh[mode])
        for mode in modes
    }
    road_flow = sum(dispatched.values())
    total_want = total_carried + total_fresh
    saturation = road_flow / cap if cap > 0 else 0.0
    demand_saturation = total_want / cap if cap > 0 else 0.0
    ration = road_flow / total_want if total_want > 0 else 1.0

    return {
        "dispatched": dispatched,
        "road_queue": new_road_queue,
        "road_flow": road_flow,
        "ration": ration,
        "saturation": saturation,
        "demand_saturation": demand_saturation,
        "total_want": total_want,
    }


def update_road_state(
    state: dict[str, Any],
    road_flow: float,
    demand_saturation: float | None = None,
) -> dict[str, Any]:
    state["road"]["flow"] = float(road_flow)
    state["road"]["saturation"] = road_flow / state["road"]["capacity_per_step"]
    if demand_saturation is None:
        demand_saturation = state["road"]["saturation"]
    state["road"]["demand_saturation"] = float(demand_saturation)
    # Congestion level is classified on the demand-side saturation so the
    # "oversaturated" level still fires when the road is the binding constraint,
    # even though realised flow is now hard-capped at capacity (saturation <= 1).
    state["road"]["level"] = classify_congestion(
        state["road"]["demand_saturation"], state["road"]["thresholds"]
    )
    state["metrics"]["max_road_saturation"] = max(
        state["metrics"]["max_road_saturation"], state["road"]["saturation"]
    )
    state["metrics"]["max_road_demand_saturation"] = max(
        state["metrics"].get("max_road_demand_saturation", 0.0),
        state["road"]["demand_saturation"],
    )
    road_queue_total = sum(state.get("road_queue", {}).values())
    state["metrics"]["max_road_queue"] = max(
        state["metrics"].get("max_road_queue", 0.0), road_queue_total
    )
    return state


def build_all_initial_states(model_inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        airport_code: create_initial_state(airport_code, model_inputs)
        for airport_code in model_inputs["airports"]
    }


def main() -> None:
    model_inputs = load_model_inputs()
    states = build_all_initial_states(model_inputs)

    OUT_DIR.mkdir(exist_ok=True)
    with STATE_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(states, f, ensure_ascii=False, indent=2)

    print(f"Wrote {STATE_OUTPUT_PATH}")
    for airport_code, state in states.items():
        print(
            f"{airport_code}: berths={state['berths']}, "
            f"storage={state['storage_capacity']}, "
            f"road_capacity_per_step={state['road']['capacity_per_step']:.1f}"
        )


if __name__ == "__main__":
    main()
