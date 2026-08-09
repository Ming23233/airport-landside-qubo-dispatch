"""
07_robustness.py

Robustness evaluation of the dispatch schemes from Q2:
  - finite-action rolling-horizon MPC (05_mpc_optimizer.py)
  - QUBO-inspired simulated annealing dispatch (06_qubo_solver.py)
compared against the no-dispatch baseline queue network (04_queue_network.py).

Principle: we perturb only the "world" (demand rows + model_inputs), never the
dispatch logic. Each scheme keeps its Q2 design and faces a shifted reality, so
we measure robustness to real-world deviation, not parameter self-sensitivity.

Inputs:
  - outputs/02_demand_timeseries.csv (via each module's read_demand_rows)
  - outputs/01_model_inputs.json (via 03_state.load_model_inputs)
  - 03/04/05/06 modules loaded by path

Outputs:
  - outputs/07_robustness_oat.csv          one-factor-at-a-time sweep
  - outputs/07_robustness_monte_carlo.csv  Monte-Carlo runs + group stats
  - outputs/07_robustness_summary.csv      6 robustness metrics per group
"""

from __future__ import annotations

import copy
import csv
import importlib.util
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"

STATE_MODULE_PATH = BASE_DIR / "03_state.py"
BASELINE_MODULE_PATH = BASE_DIR / "04_queue_network.py"
MPC_MODULE_PATH = BASE_DIR / "05_mpc_optimizer.py"
QUBO_MODULE_PATH = BASE_DIR / "06_qubo_solver.py"

OAT_OUTPUT_PATH = OUT_DIR / "07_robustness_oat.csv"
MC_OUTPUT_PATH = OUT_DIR / "07_robustness_monte_carlo.csv"
SUMMARY_OUTPUT_PATH = OUT_DIR / "07_robustness_summary.csv"

VEHICLE_MODES = ["taxi", "online", "private", "bus"]

# Single baseline operating condition for the robustness study (confirmed).
BASE_PEAK = "strong_peak"
BASE_MODE = "baseline"
AIRPORTS = ["pudong", "xiaoshan"]

# Methods under test. qubo06 is the recommended dispatch scheme, so its
# robustness is evaluated against mpc05 and the no-dispatch baseline.
METHODS = ["baseline04", "mpc05", "qubo06"]

# Fixed seed so the QUBO simulated-annealing solver is reproducible across runs.
QUBO_SOLVER_SEED = 20260609

MONTE_CARLO_RUNS = 30
MONTE_CARLO_BASE_SEED = 20260609


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def select_rows(rows: list[dict[str, str]], airport: str) -> list[dict[str, str]]:
    return [
        r
        for r in rows
        if r["airport_code"] == airport
        and r["peak_scenario"] == BASE_PEAK
        and r["mode_scenario"] == BASE_MODE
    ]


# ---------------------------------------------------------------------------
# Perturbation injection: deep-copy then mutate. Never touches files on disk.
# A perturbation is a dict with optional keys:
#   demand_scale, supply_scale, service_scale, road_scale, mode_drift, noise_cv
# Missing key = nominal (no change on that axis).
# ---------------------------------------------------------------------------

GUIDANCE_MODES = ["metro", "other"]  # passengers only, no vehicle arrivals


def _scale_demand_row(row: dict[str, Any], factor: float) -> None:
    """Scale all passenger and vehicle quantities of one row in place."""
    row["total_arrival_passengers"] = to_float(row.get("total_arrival_passengers")) * factor
    for mode in VEHICLE_MODES + GUIDANCE_MODES:
        if f"{mode}_passengers" in row:
            row[f"{mode}_passengers"] = to_float(row.get(f"{mode}_passengers")) * factor
    for mode in VEHICLE_MODES:
        row[f"{mode}_vehicle_demand"] = to_float(row.get(f"{mode}_vehicle_demand")) * factor
        row[f"{mode}_vehicle_arrival"] = to_float(row.get(f"{mode}_vehicle_arrival")) * factor
    row["vehicle_demand_total"] = to_float(row.get("vehicle_demand_total")) * factor
    row["vehicle_arrival_total"] = to_float(row.get("vehicle_arrival_total")) * factor


def _apply_mode_drift(row: dict[str, Any], drift: str) -> None:
    """Move a fraction of public-transport passengers toward cars (to_car) or
    a fraction of car passengers toward public transport (to_pt). Re-derives the
    affected modes' vehicle demand/arrival from occupancy and supply factor."""
    if drift == "none":
        return
    frac = 0.20
    if drift == "to_car":
        donors, receivers = ["metro", "bus"], ["private", "online"]
    elif drift == "to_pt":
        donors, receivers = ["private", "online"], ["metro", "bus"]
    else:
        return

    moved = 0.0
    for d in donors:
        take = to_float(row.get(f"{d}_passengers")) * frac
        row[f"{d}_passengers"] = to_float(row.get(f"{d}_passengers")) - take
        moved += take
    recv_base = sum(to_float(row.get(f"{r}_passengers")) for r in receivers)
    for r in receivers:
        share = (to_float(row.get(f"{r}_passengers")) / recv_base) if recv_base > 0 else 1.0 / len(receivers)
        row[f"{r}_passengers"] = to_float(row.get(f"{r}_passengers")) + moved * share

    # Re-derive vehicle demand/arrival for vehicle modes touched by the drift.
    for mode in set(donors + receivers) & set(VEHICLE_MODES):
        occ = to_float(row.get(f"{mode}_vehicle_occupancy"), 1.0) or 1.0
        supply = to_float(row.get(f"{mode}_supply_factor"), 1.0)
        demand = to_float(row.get(f"{mode}_passengers")) / occ
        row[f"{mode}_vehicle_demand"] = demand
        row[f"{mode}_vehicle_arrival"] = demand * supply


def apply_perturbation(
    rows: list[dict[str, str]],
    model_inputs: dict[str, Any],
    perturb: dict[str, Any],
    rng: random.Random | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = copy.deepcopy(rows)
    model_inputs = copy.deepcopy(model_inputs)

    demand_scale = float(perturb.get("demand_scale", 1.0))
    supply_scale = float(perturb.get("supply_scale", 1.0))
    service_scale = float(perturb.get("service_scale", 1.0))
    road_scale = float(perturb.get("road_scale", 1.0))
    mode_drift = perturb.get("mode_drift", "none")
    noise_cv = float(perturb.get("noise_cv", 0.0))

    for row in rows:
        # cast numeric fields handled lazily by to_float; keep types float here
        if mode_drift != "none":
            _apply_mode_drift(row, mode_drift)
        if demand_scale != 1.0:
            _scale_demand_row(row, demand_scale)
        if supply_scale != 1.0:
            for mode in VEHICLE_MODES:
                row[f"{mode}_vehicle_arrival"] = to_float(row.get(f"{mode}_vehicle_arrival")) * supply_scale
            row["vehicle_arrival_total"] = to_float(row.get("vehicle_arrival_total")) * supply_scale
        if noise_cv > 0.0 and rng is not None:
            for mode in VEHICLE_MODES:
                f_p = max(0.0, 1.0 + rng.gauss(0.0, noise_cv))
                f_v = max(0.0, 1.0 + rng.gauss(0.0, noise_cv))
                row[f"{mode}_passengers"] = to_float(row.get(f"{mode}_passengers")) * f_p
                row[f"{mode}_vehicle_arrival"] = to_float(row.get(f"{mode}_vehicle_arrival")) * f_v

    if service_scale != 1.0:
        svc = model_inputs["assumptions"]["service_time_min"]
        for mode in VEHICLE_MODES:
            if mode in svc:
                svc[mode] = float(svc[mode]) * service_scale
    if road_scale != 1.0:
        for ap in model_inputs["airports"].values():
            cap = ap["road_topology"].get("estimated_capacity_per_step")
            if cap is not None:
                ap["road_topology"]["estimated_capacity_per_step"] = float(cap) * road_scale

    return rows, model_inputs


# ---------------------------------------------------------------------------
# Unified simulation driver. All three modules expose
#   simulate_scenario(rows, state_module, model_inputs) -> (output_rows, final_state)
#   summarize_scenario(output_rows, final_state) -> dict
# so we drive them identically and extract a common metric set.
# ---------------------------------------------------------------------------

METRIC_KEYS = [
    "final_passenger_queue_total",
    "final_vehicle_queue_total",
    "max_passenger_queue",
    "avg_passenger_wait_min",
    "avg_driver_wait_min",
    "max_road_saturation",
    "max_road_demand_saturation",
    "total_served_passenger",
]


def run_one(
    method: str,
    modules: dict[str, Any],
    airport: str,
    base_rows: list[dict[str, str]],
    model_inputs: dict[str, Any],
    perturb: dict[str, Any],
    rng: random.Random | None = None,
) -> dict[str, float]:
    """Run one scheme on one airport under one perturbation; return metrics."""
    rows, inputs = apply_perturbation(base_rows, model_inputs, perturb, rng=rng)
    if method == "qubo06":
        # QUBO solver needs its own seeded RNG (simulated annealing); use a fixed
        # seed so robustness results are reproducible run-to-run.
        solver_rng = random.Random(QUBO_SOLVER_SEED)
        output_rows, final_state = modules["m06"].simulate_scenario(rows, modules["state"], inputs, solver_rng)
        summary = modules["m06"].summarize_scenario(output_rows, final_state)
    else:
        module = {"baseline04": modules["m04"], "mpc05": modules["m05"]}[method]
        output_rows, final_state = module.simulate_scenario(rows, modules["state"], inputs)
        summary = module.summarize_scenario(output_rows, final_state)
    metrics = {k: to_float(summary.get(k)) for k in METRIC_KEYS}
    metrics["total_metro_shift_passengers"] = to_float(summary.get("total_metro_shift_passengers"))
    return metrics


def least_squares_slope(xs: list[float], ys: list[float]) -> float:
    """Plain-Python OLS slope of y on x (no numpy)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / denom


# ---------------------------------------------------------------------------
# OAT sweep: one factor varies, others nominal. Each axis lists its own grid;
# value 1.0 / "none" is the nominal point shared across axes.
# ---------------------------------------------------------------------------

OAT_AXES = {
    "demand_scale": [0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
    "service_scale": [1.0, 1.1, 1.2],
    "road_scale": [1.0, 0.9, 0.8],
    "supply_scale": [1.0, 0.9, 0.8],
    "mode_drift": ["none", "to_car", "to_pt"],
}
NOMINAL = {"demand_scale": 1.0, "service_scale": 1.0, "road_scale": 1.0, "supply_scale": 1.0, "mode_drift": "none"}


def run_oat(modules, base_rows, model_inputs) -> list[dict[str, Any]]:
    out_rows: list[dict[str, Any]] = []
    for airport in AIRPORTS:
        rows_ap = select_rows(base_rows, airport)
        for axis, grid in OAT_AXES.items():
            for level in grid:
                perturb = {axis: level}
                for method in METHODS:
                    metrics = run_one(method, modules, airport, rows_ap, model_inputs, perturb)
                    rec = {
                        "airport": airport,
                        "axis": axis,
                        "level": level,
                        "method": method,
                    }
                    rec.update({k: round(v, 4) for k, v in metrics.items()})
                    out_rows.append(rec)
    return out_rows


def run_monte_carlo(modules, base_rows, model_inputs) -> list[dict[str, Any]]:
    mc_rows: list[dict[str, Any]] = []
    cv_grid = [0.0, 0.1, 0.2, 0.3]
    for airport in AIRPORTS:
        rows_ap = select_rows(base_rows, airport)
        for cv in cv_grid:
            runs = 1 if cv == 0.0 else MONTE_CARLO_RUNS
            for method in ["mpc05", "qubo06"]:
                for run_idx in range(runs):
                    rng = random.Random(MONTE_CARLO_BASE_SEED + run_idx)
                    metrics = run_one(
                        method, modules, airport, rows_ap, model_inputs,
                        {"noise_cv": cv}, rng=rng,
                    )
                    rec = {
                        "airport": airport,
                        "noise_cv": cv,
                        "method": method,
                        "run": run_idx,
                    }
                    rec.update({k: round(v, 4) for k, v in metrics.items()})
                    mc_rows.append(rec)
    return mc_rows


# ---------------------------------------------------------------------------
# Robustness metrics derived from OAT + Monte-Carlo tables.
# ---------------------------------------------------------------------------

def nominal_metric(oat_rows, airport, method, key) -> float:
    for r in oat_rows:
        if r["airport"] == airport and r["method"] == method and r["axis"] == "demand_scale" and r["level"] == 1.0:
            return to_float(r[key])
    return 0.0


def summarize_robustness(oat_rows, mc_rows) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    # --- OAT-based metrics per (airport, method, axis) ---
    for airport in AIRPORTS:
        for method in METHODS:
            nom_pq = nominal_metric(oat_rows, airport, method, "final_passenger_queue_total")
            nom_pw = nominal_metric(oat_rows, airport, method, "avg_passenger_wait_min")
            base04_pq = nominal_metric(oat_rows, airport, "baseline04", "final_passenger_queue_total")
            for axis in OAT_AXES:
                pts = [r for r in oat_rows if r["airport"] == airport and r["method"] == method and r["axis"] == axis]
                if not pts:
                    continue
                pqs = [to_float(p["final_passenger_queue_total"]) for p in pts]
                pws = [to_float(p["avg_passenger_wait_min"]) for p in pts]
                # 失败信号用需求侧饱和度：道路硬约束把实际 saturation 钳死在≤1，
                # 旧版用 max_road_saturation>1 会恒为 0、指标失效。demand_saturation
                # 是去掉硬约束后本应达到的拥堵压力(可>1)，才是真实的过饱和信号。
                sats = [to_float(p["max_road_demand_saturation"]) for p in pts]
                # numeric axes get a slope; categorical (mode_drift) gets 0
                numeric = axis != "mode_drift"
                xs = [float(p["level"]) for p in pts] if numeric else []
                slope_pq = least_squares_slope(xs, pqs) if numeric else 0.0
                worst_pq = max(pqs)
                worst_pw = max(pws)
                worst_sat = max(sats)
                oversat_freq = sum(1 for s in sats if s > 1.0) / len(sats)
                # advantage retention vs baseline04 at the worst point of this axis
                worst_idx = pqs.index(max(pqs))
                adv = (base04_pq - pqs[worst_idx]) / base04_pq if base04_pq > 0 else 0.0
                retention_pq = nom_pq / worst_pq if worst_pq > 0 else 0.0
                summary.append({
                    "airport": airport, "method": method, "axis": axis, "kind": "oat",
                    "nominal_pq": round(nom_pq, 1),
                    "worst_pq": round(worst_pq, 1),
                    "worst_pw_min": round(worst_pw, 1),
                    "worst_sat": round(worst_sat, 3),
                    "retention_pq_worst": round(retention_pq, 3),
                    "advantage_vs_base_worst": round(adv, 3),
                    "sensitivity_slope_pq": round(slope_pq, 1),
                    "oversat_freq": round(oversat_freq, 3),
                    "mc_mean_pq": "", "mc_std_pq": "", "mc_cv_pq": "", "mc_p90_pq": "",
                })
    # --- Monte-Carlo stability per (airport, method, cv) ---
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in mc_rows:
        groups[(r["airport"], r["method"], r["noise_cv"])].append(r)
    for (airport, method, cv), recs in sorted(groups.items()):
        if cv == 0.0:
            continue
        pqs = [to_float(r["final_passenger_queue_total"]) for r in recs]
        mean = statistics.mean(pqs)
        std = statistics.pstdev(pqs)
        cv_pq = std / mean if mean > 0 else 0.0
        p90 = sorted(pqs)[max(0, int(round(0.9 * len(pqs))) - 1)]
        summary.append({
            "airport": airport, "method": method, "axis": f"noise_cv={cv}", "kind": "monte_carlo",
            "nominal_pq": "", "worst_pq": round(max(pqs), 1), "worst_pw_min": "", "worst_sat": "",
            "retention_pq_worst": "", "advantage_vs_base_worst": "", "sensitivity_slope_pq": "",
            "oversat_freq": "",
            "mc_mean_pq": round(mean, 1), "mc_std_pq": round(std, 1),
            "mc_cv_pq": round(cv_pq, 4), "mc_p90_pq": round(p90, 1),
        })
    return summary


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})


def find_failure_threshold(oat_rows, airport, method) -> float | None:
    """Smallest demand_scale at which the road first becomes over-saturated.

    Realised saturation is now hard-capped at 1.0 by road rationing, so failure is
    detected on demand-side saturation (the uncapped want/capacity ratio): the
    point where demand first exceeds road capacity and queueing/rationing begins.
    """
    pts = sorted(
        [r for r in oat_rows if r["airport"] == airport and r["method"] == method and r["axis"] == "demand_scale"],
        key=lambda r: float(r["level"]),
    )
    for p in pts:
        if to_float(p["max_road_demand_saturation"]) > 1.0:
            return float(p["level"])
    return None


def main() -> None:
    state_module = load_module("traffic_state", STATE_MODULE_PATH)
    m04 = load_module("queue_network", BASELINE_MODULE_PATH)
    m05 = load_module("mpc_optimizer", MPC_MODULE_PATH)
    m06 = load_module("qubo_solver", QUBO_MODULE_PATH)
    modules = {"state": state_module, "m04": m04, "m05": m05, "m06": m06}

    model_inputs = state_module.load_model_inputs()
    base_rows = m04.read_demand_rows()

    print("Running OAT sweep ...")
    oat_rows = run_oat(modules, base_rows, model_inputs)
    print(f"  {len(oat_rows)} OAT records")

    print("Running Monte-Carlo ...")
    mc_rows = run_monte_carlo(modules, base_rows, model_inputs)
    print(f"  {len(mc_rows)} Monte-Carlo records")

    summary = summarize_robustness(oat_rows, mc_rows)

    OUT_DIR.mkdir(exist_ok=True)
    write_csv(OAT_OUTPUT_PATH, oat_rows)
    write_csv(MC_OUTPUT_PATH, mc_rows)
    write_csv(SUMMARY_OUTPUT_PATH, summary)

    print(f"Wrote {OAT_OUTPUT_PATH}")
    print(f"Wrote {MC_OUTPUT_PATH}")
    print(f"Wrote {SUMMARY_OUTPUT_PATH}")

    print("\n=== Failure thresholds (first demand_scale with saturation > 1.0) ===")
    for airport in AIRPORTS:
        for method in METHODS:
            thr = find_failure_threshold(oat_rows, airport, method)
            print(f"  {airport:9s} {method:10s} -> {thr if thr is not None else 'no failure in range'}")


if __name__ == "__main__":
    main()



