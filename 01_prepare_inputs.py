"""
01_prepare_inputs.py

Prepare model input data for the airport traffic-center demand generator.

Outputs:
  - outputs/01_model_inputs.json
  - outputs/01_airport_summary.csv

The script combines existing CSV files with supplemental parameters extracted
from the provided problem data. Parameters without direct measurements are kept
as explicit assumptions so later modules can change them easily.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "sj"
FIG_DIR = DATA_DIR / "figures"
OUT_DIR = BASE_DIR / "outputs"


AIRPORT_NAME_MAP = {
    "上海/浦东": "pudong",
    "杭州/萧山": "xiaoshan",
}

DISPLAY_NAME = {
    "pudong": "上海浦东国际机场",
    "xiaoshan": "杭州萧山国际机场",
}


ASSUMPTIONS = {
    "time": {
        "dt_min": 5,
        "mpc_horizon_steps": 6,
        "mpc_horizon_min": 30,
    },
    "arrival_ratio": 0.50,
    "peak_hour_ratio_scenarios": {
        "normal_peak": 0.10,
        "strong_peak": 0.12,
        "extreme_peak": 0.15,
    },
    "mode_share_scenarios": {
        "baseline": {
            "taxi": 0.12,
            "online": 0.20,
            "private": 0.23,
            "bus": 0.08,
            "metro": 0.34,
            "other": 0.03,
        },
        "car_intensive": {
            "taxi": 0.15,
            "online": 0.25,
            "private": 0.28,
            "bus": 0.06,
            "metro": 0.24,
            "other": 0.02,
        },
        "public_transport_intensive": {
            "taxi": 0.10,
            "online": 0.15,
            "private": 0.18,
            "bus": 0.10,
            "metro": 0.45,
            "other": 0.02,
        },
    },
    "vehicle_occupancy": {
        "taxi": 1.6,
        "online": 1.8,
        "private": 2.2,
        "bus": 35.0,
    },
    "service_time_min": {
        "taxi": 3.0,
        "online": 4.0,
        "private": 5.0,
        "bus": 10.0,
    },
    "time_window_min": {
        "online_early": 5,
        "online_late": 10,
        "private_max_dwell": 3,
    },
    "road_thresholds": {
        "normal": 0.70,
        "warning": 0.90,
        "safe_control": 0.85,
    },
    "objective_weights": {
        "passenger_wait": 1.0,
        "driver_wait": 0.6,
        "road_congestion": 1.2,
        "driver_fairness": 0.4,
        "guidance_penalty": 0.2,
    },
}


SUPPLEMENTAL = {
    "pudong": {
        "facilities": {
            "taxi_pickup_locations": ["T1到达12号门外", "T2到达26号门外"],
            "taxi_berths": None,
            "online_pickup_points": 90,
            "online_pickup_zones": None,
            "parking_capacity": {
                "P1": 2772,
                "P2": 2401,
                "P4": 4850,
                "total": 2772 + 2401 + 4850,
            },
            "p4_shuttle_headway_min": {
                "peak": 10,
                "off_peak": 15,
            },
            "vehicle_storage_capacity": {
                "taxi": None,
                "online": None,
                "private": 2772 + 2401 + 4850,
                "bus": None,
            },
        },
        "calibration": {
            "daily_vehicle_flow": {},
            "driver_wait_min": {},
            "special_peak": {
                "spring_festival_daily_passengers": 257000,
            },
        },
    },
    "xiaoshan": {
        "facilities": {
            "taxi_pickup_locations": ["T3到达层14号门外", "T4与交通中心F1层连廊处"],
            "taxi_berths": 18,
            "online_pickup_points": None,
            "online_pickup_zones": 3,
            "parking_capacity": {
                "traffic_center": 4400,
                "total": 4400,
            },
            "vehicle_storage_capacity": {
                "taxi": 1490,
                "online": 1450,
                "private": 5789,
                "bus": None,
            },
        },
        "calibration": {
            "metro_share_observed": 0.34,
            "daily_vehicle_flow": {
                "total": 100000,
                "taxi": 4000,
                "online": 7000,
                "online_b2_zone": 3000,
            },
            "driver_wait_min": {
                "taxi": [300, 360],
                "online": [30, 60],
            },
        },
    },
}


ROAD_CAPACITY_BY_CLASS_PER_HOUR = {
    "motorway": 2200,
    "motorway_link": 1400,
    "trunk": 1800,
    "trunk_link": 1200,
    "primary": 1400,
    "primary_link": 900,
    "secondary": 1000,
    "secondary_link": 700,
    "tertiary": 700,
    "tertiary_link": 500,
    "residential": 350,
    "service": 250,
    "unclassified": 400,
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(value: str) -> float:
    return float(str(value).replace(",", "").strip())


def parse_road_stats(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    result = {
        "airport": None,
        "nodes": None,
        "edges": None,
        "average_degree": None,
        "intersection_nodes_degree_ge_3": None,
        "dead_end_nodes_degree_1": None,
        "road_class_edge_count": {},
        "top_road_name_edge_count": {},
    }

    section = "metrics"
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        left, right = [part.strip() for part in line.split(",", 1)]
        if left == "road_class":
            section = "road_class"
            continue
        if left == "top_road_name":
            section = "top_road_name"
            continue

        if section == "metrics":
            if left in result:
                if left == "airport":
                    result[left] = right
                elif left == "average_degree":
                    result[left] = float(right)
                else:
                    result[left] = int(float(right))
        elif section == "road_class":
            result["road_class_edge_count"][left] = int(float(right))
        elif section == "top_road_name":
            result["top_road_name_edge_count"][left] = int(float(right))

    result["estimated_capacity_per_hour"] = estimate_road_capacity(result["road_class_edge_count"])
    result["estimated_capacity_per_step"] = round(
        result["estimated_capacity_per_hour"] * ASSUMPTIONS["time"]["dt_min"] / 60
    )
    return result


def estimate_road_capacity(class_counts: dict[str, int]) -> int:
    if not class_counts:
        return 0

    weighted_sum = 0
    counted_edges = 0
    for road_class, edge_count in class_counts.items():
        capacity = ROAD_CAPACITY_BY_CLASS_PER_HOUR.get(road_class)
        if capacity is None:
            continue
        weighted_sum += capacity * edge_count
        counted_edges += edge_count

    if counted_edges == 0:
        return 0


    # The topology covers a surrounding network, not one gate. Use a conservative
    # bottleneck factor to produce a core-area control capacity for simulation.
    average_edge_capacity = weighted_sum / counted_edges
    bottleneck_factor = 0.18
    return round(average_edge_capacity * bottleneck_factor)


def parse_local_stats(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    result = {
        "airport": None,
        "nodes": None,
        "edges": None,
        "intersections_degree_ge_3": None,
        "feature_records": None,
        "road_class_edge_count": {},
        "feature_count": {},
    }

    section = "metrics"
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if parts[0] == "road_class":
            section = "road_class"
            continue
        if parts[0] == "feature_layer":
            section = "feature"
            continue

        if section == "metrics" and len(parts) >= 2:
            key, value = parts[0], parts[1]
            if key in result:
                result[key] = value if key == "airport" else int(float(value))
        elif section == "road_class" and len(parts) >= 2:
            result["road_class_edge_count"][parts[0]] = int(float(parts[1]))
        elif section == "feature" and len(parts) >= 3:
            result["feature_count"][f"{parts[0]}:{parts[1]}"] = int(float(parts[2]))

    return result


def build_airport_inputs() -> dict:
    core_rows = read_csv_rows(DATA_DIR / "airport_core_compare.csv")
    airports: dict[str, dict] = {}

    for row in core_rows:
        if row["年份"] != "2025":
            continue
        code = AIRPORT_NAME_MAP.get(row["机场"])
        if not code:
            continue

        passenger_throughput = to_float(row["旅客吞吐量"])
        movements = to_float(row["起降架次"])
        daily_passengers = to_float(row["日均旅客量"])
        daily_movements = to_float(row["日均起降架次"])

        airports[code] = {
            "code": code,
            "name": DISPLAY_NAME[code],
            "core": {
                "year": 2025,
                "passenger_throughput": passenger_throughput,
                "aircraft_movements": movements,
                "daily_passengers": daily_passengers,
                "daily_movements": daily_movements,
                "passengers_per_movement": round(passenger_throughput / movements, 2),
            },
            "supplemental": SUPPLEMENTAL[code],
        }

    airports["pudong"]["road_topology"] = parse_road_stats(
        FIG_DIR / "pudong_road_topology_stats.csv"
    )
    airports["xiaoshan"]["road_topology"] = parse_road_stats(
        FIG_DIR / "xiaoshan_road_topology_stats.csv"
    )
    airports["pudong"]["local_facility_stats"] = parse_local_stats(
        FIG_DIR / "pudong_local_facility_local_stats.csv"
    )
    airports["xiaoshan"]["local_facility_stats"] = parse_local_stats(
        FIG_DIR / "xiaoshan_local_facility_local_stats.csv"
    )

    for airport in airports.values():
        airport["derived"] = derive_demand_seed(airport)

    return {
        "metadata": {
            "source_dir": str(DATA_DIR),
            "purpose": "prepared inputs for demand generator and dynamic dispatch simulation",
        },
        "assumptions": ASSUMPTIONS,
        "airports": airports,
    }


def derive_demand_seed(airport: dict) -> dict:
    daily_passengers = airport["core"]["daily_passengers"]
    arrival_ratio = ASSUMPTIONS["arrival_ratio"]
    dt_min = ASSUMPTIONS["time"]["dt_min"]
    vehicle_occupancy = ASSUMPTIONS["vehicle_occupancy"]

    scenarios = {}
    for peak_name, peak_ratio in ASSUMPTIONS["peak_hour_ratio_scenarios"].items():
        peak_hour_arrival_passengers = daily_passengers * arrival_ratio * peak_ratio
        peak_step_arrival_passengers = peak_hour_arrival_passengers * dt_min / 60

        scenarios[peak_name] = {
            "peak_hour_arrival_passengers": round(peak_hour_arrival_passengers, 2),
            "peak_step_arrival_passengers": round(peak_step_arrival_passengers, 2),
            "mode_demands": {},
        }

        for share_name, shares in ASSUMPTIONS["mode_share_scenarios"].items():
            mode_demands = {}
            for mode, share in shares.items():
                passenger_per_hour = peak_hour_arrival_passengers * share
                passenger_per_step = peak_step_arrival_passengers * share
                vehicle_per_hour = None
                vehicle_per_step = None
                if mode in vehicle_occupancy:
                    vehicle_per_hour = passenger_per_hour / vehicle_occupancy[mode]
                    vehicle_per_step = passenger_per_step / vehicle_occupancy[mode]
                mode_demands[mode] = {
                    "passenger_per_hour": round(passenger_per_hour, 2),
                    "passenger_per_step": round(passenger_per_step, 2),
                    "vehicle_per_hour": None if vehicle_per_hour is None else round(vehicle_per_hour, 2),
                    "vehicle_per_step": None if vehicle_per_step is None else round(vehicle_per_step, 2),
                }
            scenarios[peak_name]["mode_demands"][share_name] = mode_demands

    return scenarios


def write_summary_csv(model_inputs: dict) -> None:
    path = OUT_DIR / "01_airport_summary.csv"
    rows = []
    for code, airport in model_inputs["airports"].items():
        facilities = airport["supplemental"]["facilities"]
        road = airport["road_topology"]
        rows.append(
            {
                "airport_code": code,
                "airport_name": airport["name"],
                "daily_passengers": airport["core"]["daily_passengers"],
                "daily_movements": airport["core"]["daily_movements"],
                "passengers_per_movement": airport["core"]["passengers_per_movement"],
                "taxi_berths": facilities.get("taxi_berths"),
                "online_pickup_zones": facilities.get("online_pickup_zones"),
                "online_pickup_points": facilities.get("online_pickup_points"),
                "parking_total": facilities.get("parking_capacity", {}).get("total"),
                "taxi_storage_capacity": facilities.get("vehicle_storage_capacity", {}).get("taxi"),
                "online_storage_capacity": facilities.get("vehicle_storage_capacity", {}).get("online"),
                "private_storage_capacity": facilities.get("vehicle_storage_capacity", {}).get("private"),
                "road_nodes": road.get("nodes"),
                "road_edges": road.get("edges"),
                "road_avg_degree": road.get("average_degree"),
                "road_est_capacity_per_hour": road.get("estimated_capacity_per_hour"),
                "road_est_capacity_per_step": road.get("estimated_capacity_per_step"),
            }
        )

    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    model_inputs = build_airport_inputs()

    json_path = OUT_DIR / "01_model_inputs.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(model_inputs, f, ensure_ascii=False, indent=2)

    write_summary_csv(model_inputs)

    print(f"Wrote {json_path}")
    print(f"Wrote {OUT_DIR / '01_airport_summary.csv'}")


if __name__ == "__main__":
    main()
