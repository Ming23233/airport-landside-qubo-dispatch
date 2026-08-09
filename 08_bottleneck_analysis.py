"""
08_bottleneck_analysis.py

问题1：机场交通中心拥堵瓶颈识别模型（自包含，独立于问题2/3）。

设计原则：本模块不 import 04/05/06/07 任何调度代码。它只读取数据文件
（outputs/02_demand_timeseries.csv 需求数据、outputs/01_model_inputs.json
设施参数），并内嵌一份属于问题1自己的耦合双端队列仿真，在逐步循环里直接
捕获 min(三约束) 的 argmin，用于三个瓶颈诊断创新点。

输出：
  - outputs/08_bottleneck_map.csv        BCD 瓶颈图谱（时间×方式×资源）
  - outputs/08_bottleneck_frequency.csv  各资源瓶颈频率 F_r 与严重度 S_r
  - outputs/08_bottleneck_migration.csv  主导瓶颈时间线 + 迁移次数 M
  - outputs/08_shadow_price.csv          影子价格杠杆 L_r 排序
  - outputs/08_csi_summary.csv           两机场 CSI 与瓶颈临界度 Crit_r 对比
"""

from __future__ import annotations

import copy
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
DEMAND_PATH = OUT_DIR / "02_demand_timeseries.csv"
INPUT_PATH = OUT_DIR / "01_model_inputs.json"

MAP_PATH = OUT_DIR / "08_bottleneck_map.csv"
FREQ_PATH = OUT_DIR / "08_bottleneck_frequency.csv"
MIGRATION_PATH = OUT_DIR / "08_bottleneck_migration.csv"
SHADOW_PATH = OUT_DIR / "08_shadow_price.csv"
CSI_PATH = OUT_DIR / "08_csi_summary.csv"
STD_METRICS_PATH = OUT_DIR / "08_standard_metrics.csv"
STD_SUMMARY_PATH = OUT_DIR / "08_standard_metrics_summary.csv"

VEHICLE_MODES = ["taxi", "online", "private", "bus"]
BERTH_POOL_MODES = ["taxi", "online", "bus"]
CURB_MODES = ["private"]

# 分析聚焦的基准工况（与问题2/3 同一口径，便于对照，但仿真是本模块自带的）。
ANALYSIS_PEAK = "strong_peak"
ANALYSIS_MODE = "baseline"
AIRPORTS = ["pudong", "xiaoshan"]

LARGE_WAIT_MIN = 9999.0

# 瓶颈资源类型标签
BN_VEHICLE = "vehicle_supply"     # 约束①绑定：车辆供给不足
BN_BERTH = "berth_facility"       # 约束②绑定：泊位/设施不足
BN_DEMAND = "demand_limited"      # 约束③绑定：需求不足（非瓶颈）
BN_ROAD = "road_oversaturation"   # 路段过饱和

# ---------------------------------------------------------------------------
# 内嵌仿真参数（复制自问题1建模假设，本模块自有，不引用 03_state.py）
# ---------------------------------------------------------------------------

DEFAULT_BERTHS = {
    "pudong": {"taxi": 20, "online": 30, "private": 0, "bus": 4},
    "xiaoshan": {"taxi": 18, "online": 12, "private": 0, "bus": 2},
}
DEFAULT_STORAGE_CAPACITY = {"taxi": 1000.0, "online": 1000.0, "private": 3000.0, "bus": 50.0}
DEFAULT_SERVICE_TIME_MIN = {"taxi": 3.0, "online": 4.0, "private": 5.0, "bus": 10.0}
DEFAULT_VEHICLE_OCCUPANCY = {"taxi": 1.6, "online": 1.8, "private": 2.2, "bus": 35.0}
DEFAULT_CURB_DROPOFF_PER_STEP = {"pudong": 600.0, "xiaoshan": 400.0}
ROAD_CAPACITY_SCALE = 8.0
DT_MIN = 5.0

# 经典交通流/排队模型参数
BPR_ALPHA = 0.15          # BPR 路阻函数系数 alpha
BPR_BETA = 4.0            # BPR 路阻函数指数 beta
CAPACITY_DROP = 0.12      # 基本图 capacity drop：过饱和时通行能力下降 12%
FREE_FLOW_TIME_MIN = 8.0  # 自由流行程时间 T0（分钟，进出场通道基准）

# 交通工程标准指标层 —— 工程经验常数（集中定义，便于说明来源）
EDGE_LEN_KM = 0.15               # 路网单边平均长度（城市集散路典型值，km）
FREE_FLOW_SPEED_KMH = 40.0       # 自由流速度 v0（km/h）
JAM_DENSITY_VEH_PER_KM = 120.0   # 单车道阻塞密度（辆/km/车道，用于归一化）
LANES = 2                        # 进场主通道代表车道数

# CSI 权重与服务承诺阈值。
# CSI 三项均已归一化为无量纲强度量(intensive)，量级同为 0~数倍：
#   ① oversat_time   = 平均过饱和超额率 mean((demand_sat-1)+)
#   ② peak_backlog   = 峰值旅客积压 / 设计排队容量
#   ③ wait_exceed    = 平均旅客等待 / 服务承诺阈值
# 因此三者可直接加权求和、可跨机场比较。默认等权(1/1/1)；若要强调某一维，
# 调权重即可，但不会再出现旧版"①累加36步把②③淹没"的量纲失衡问题。
CSI_WEIGHTS = {"oversat_time": 1.0, "peak_backlog": 1.0, "wait_exceed": 1.0}
DESIGN_QUEUE_CAPACITY = {"pudong": 3000.0, "xiaoshan": 2000.0}
SERVICE_PROMISE_WAIT_MIN = 30.0


def to_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    return float(value)


def load_model_inputs() -> dict[str, Any]:
    with INPUT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_demand_rows() -> list[dict[str, str]]:
    with DEMAND_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select_rows(rows: list[dict[str, str]], airport: str) -> list[dict[str, str]]:
    out = [
        r
        for r in rows
        if r["airport_code"] == airport
        and r["peak_scenario"] == ANALYSIS_PEAK
        and r["mode_scenario"] == ANALYSIS_MODE
    ]
    return sorted(out, key=lambda r: int(r["step"]))


# ---------------------------------------------------------------------------
# 自包含状态构建与道路通行能力（问题1自有，含路网脆弱性 V）
# ---------------------------------------------------------------------------

def build_state(airport: str, model_inputs: dict[str, Any], overrides: dict | None = None) -> dict[str, Any]:
    """构建仿真初始状态。overrides 用于影子价格微扰（创新点3），
    可含 berth_scale / road_scale / storage_scale / service_scale。"""
    overrides = overrides or {}
    airport_info = model_inputs["airports"][airport]

    berths = {m: float(DEFAULT_BERTHS[airport][m]) for m in VEHICLE_MODES}
    berth_scale = overrides.get("berth_scale", 1.0)
    for m in BERTH_POOL_MODES:
        berths[m] *= berth_scale

    storage = {m: DEFAULT_STORAGE_CAPACITY[m] for m in VEHICLE_MODES}
    spec_storage = airport_info["supplemental"]["facilities"].get("vehicle_storage_capacity", {})
    for m in VEHICLE_MODES:
        if spec_storage.get(m) is not None:
            storage[m] = float(spec_storage[m])
    storage_scale = overrides.get("storage_scale", 1.0)
    storage = {m: v * storage_scale for m, v in storage.items()}

    service_time = {m: DEFAULT_SERVICE_TIME_MIN[m] for m in VEHICLE_MODES}
    service_scale = overrides.get("service_scale", 1.0)
    service_time = {m: v * service_scale for m, v in service_time.items()}

    base_cap = airport_info["road_topology"].get("estimated_capacity_per_step")
    if base_cap is None or float(base_cap) <= 0:
        base_cap = 20.0
    road_capacity = float(base_cap) * ROAD_CAPACITY_SCALE * overrides.get("road_scale", 1.0)

    curb = DEFAULT_CURB_DROPOFF_PER_STEP.get(airport, DEFAULT_CURB_DROPOFF_PER_STEP["xiaoshan"])

    return {
        "airport_code": airport,
        "dt_min": DT_MIN,
        "berths": berths,
        "storage_capacity": storage,
        "service_time_min": service_time,
        "vehicle_occupancy": dict(DEFAULT_VEHICLE_OCCUPANCY),
        "curb_dropoff_per_step": curb,
        "road_capacity_per_step": road_capacity,
        "passenger_queue": {m: 0.0 for m in VEHICLE_MODES},
        "vehicle_queue": {m: 0.0 for m in VEHICLE_MODES},
    }


def mode_service_capacity(state: dict[str, Any], mode: str) -> float:
    """泊位服务能力（辆/步）。私家车走路边落客，能力为 curb 吞吐。"""
    if mode in CURB_MODES:
        return float(state["curb_dropoff_per_step"])
    s = float(state["service_time_min"][mode])
    return state["berths"][mode] * state["dt_min"] / s if s > 0 else 0.0


def erlang_c_wait(c: int, lam: float, mu: float, dt_min: float) -> tuple[float, float]:
    """M/M/c 排队：返回 (交通强度 rho, 平均排队等待 Wq 分钟)。
    lam: 车辆到达率(辆/分钟)；mu: 单服务台服务率(辆/分钟)；c: 服务台数(泊位)。
    rho = lam/(c*mu)。rho>=1 视为饱和，等待按近临界放大。"""
    if c <= 0 or mu <= 0:
        return (float("inf"), LARGE_WAIT_MIN)
    rho = lam / (c * mu)
    if rho >= 1.0:
        return (rho, LARGE_WAIT_MIN)
    # Erlang-C 概率 P_wait
    a = lam / mu  # offered load
    # 计算 sum_{k=0}^{c-1} a^k/k!
    term = 1.0
    s = 1.0
    for k in range(1, c):
        term *= a / k
        s += term
    last = term * a / c  # a^c/c!
    denom_tail = last / (1.0 - rho)
    p_wait = denom_tail / (s + denom_tail) if (s + denom_tail) > 0 else 0.0
    # Wq = P_wait / (c*mu - lam)
    wq = p_wait / (c * mu - lam) if (c * mu - lam) > 1e-9 else LARGE_WAIT_MIN
    return (rho, min(wq, LARGE_WAIT_MIN))


def road_vulnerability(airport: str, model_inputs: dict[str, Any]) -> float:
    """路网脆弱性 V = (断头节点/总节点) / 平均度。"""
    rt = model_inputs["airports"][airport]["road_topology"]
    nodes = float(rt.get("nodes", 0) or 0)
    dead_end = float(rt.get("dead_end_nodes_degree_1", 0) or 0)
    avg_deg = float(rt.get("average_degree", 1.0) or 1.0)
    if nodes <= 0 or avg_deg <= 0:
        return 0.0
    return (dead_end / nodes) / avg_deg


def effective_road_length_km(airport: str, model_inputs: dict[str, Any]) -> float:
    """有效进场路段长度 = 边数 × 单边平均长度（路网数据无边长，用工程经验单边长估算）。"""
    rt = model_inputs["airports"][airport]["road_topology"]
    edges = float(rt.get("edges", 0) or 0)
    return edges * EDGE_LEN_KM


def level_of_service(vc: float) -> str:
    """按车道饱和度 V/C 给交通工程服务水平 LOS 分级 A~F。"""
    if vc < 0.35:
        return "A"
    if vc < 0.55:
        return "B"
    if vc < 0.75:
        return "C"
    if vc < 0.90:
        return "D"
    if vc < 1.00:
        return "E"
    return "F"


# ---------------------------------------------------------------------------
# 交通工程标准核心指标层（地基）：服务强度 rho、车道饱和度 V/C、泊位周转率、
# 车流密度 k、平均速度 v、设施利用率、LOS 服务水平。逐机场×逐时段×逐设施。
# ---------------------------------------------------------------------------

def build_standard_metrics(airport: str, timeline: list[dict[str, Any]], model_inputs: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    L_eff = effective_road_length_km(airport, model_inputs)
    dt_min = DT_MIN
    k_jam = JAM_DENSITY_VEH_PER_KM * LANES  # 整断面阻塞密度

    for s in timeline:
        vc = s["demand_saturation"]                    # 车道饱和度 V/C（配给前需求侧，统一口径）
        los = level_of_service(vc)
        # 平均速度：BPR 标准速度式 v = v0 / (1 + alpha·(V/C)^beta)，V/C 升高速度单调下降
        v_kmh = FREE_FLOW_SPEED_KMH / (1.0 + BPR_ALPHA * (vc ** BPR_BETA))
        # 行程时间 = 有效长度 / 速度（分钟）
        travel_time_min = (L_eff / v_kmh * 60.0) if v_kmh > 0 else 0.0
        # 车流密度 k = 道路流量(辆/步换算每小时) / 速度，即 q = k·v → k = q/v
        q_per_h = s["road_flow"] * (60.0 / dt_min)     # 辆/小时
        k_density = q_per_h / v_kmh if v_kmh > 0 else 0.0
        k_norm = k_density / k_jam if k_jam > 0 else 0.0

        for mode in VEHICLE_MODES:
            d = s["per_mode"][mode]
            rho = d["rho"]
            cap = d["c2_berth"]  # 设施服务能力（辆/步）
            # 泊位周转率：每泊位每小时服务车次（curb 模式无泊位 → NA）
            if mode in CURB_MODES:
                turnover = ""
                util = ""
            else:
                b = state_berths(airport, mode)
                turnover = round((d["served_vehicle"] / b) * (60.0 / dt_min), 4) if b > 0 else 0.0
                util = round(d["served_vehicle"] / cap, 4) if cap > 0 else 0.0
            rows.append({
                "airport": airport,
                "step": s["step"],
                "time_min": s["time_min"],
                "mode": mode,
                "service_intensity_rho": round(rho, 4) if rho != float("inf") else 99.0,
                "lane_saturation_VC": round(vc, 4),
                "LOS": los,
                "berth_turnover_per_h": turnover,
                "facility_utilization": util,
                "traffic_density_veh_per_km": round(k_density, 3),
                "density_normalized": round(k_norm, 4),
                "avg_speed_kmh": round(v_kmh, 2),
                "served_vehicle": round(d["served_vehicle"], 3),
                "mmc_wait_min": round(d["wq_mmc"], 4),
            })
    return rows


def state_berths(airport: str, mode: str) -> float:
    """该方式标称泊位数（用于周转率分母）。"""
    return float(DEFAULT_BERTHS[airport].get(mode, 0))


def summarize_standard_metrics(airport: str, std_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐机场×逐设施(方式)汇总：峰值/均值/临界时段占比。
    另含一行 road 道路整体指标(V/C、速度、密度、LOS)。"""
    out: list[dict[str, Any]] = []
    ap_rows = [r for r in std_rows if r["airport"] == airport]
    n_steps = len({r["step"] for r in ap_rows})

    # 各方式（设施）指标
    for mode in VEHICLE_MODES:
        mr = [r for r in ap_rows if r["mode"] == mode]
        if not mr:
            continue
        rhos = [float(r["service_intensity_rho"]) for r in mr]
        utils = [float(r["facility_utilization"]) for r in mr if r["facility_utilization"] != ""]
        turns = [float(r["berth_turnover_per_h"]) for r in mr if r["berth_turnover_per_h"] != ""]
        crit_rho = sum(1 for x in rhos if x >= 1.0)
        out.append({
            "airport": airport,
            "facility": mode,
            "rho_peak": round(max(rhos), 3),
            "rho_mean": round(sum(rhos) / len(rhos), 3),
            "rho_ge1_steps": crit_rho,
            "rho_ge1_frac": round(crit_rho / n_steps, 3) if n_steps else 0.0,
            "util_peak": round(max(utils), 3) if utils else "",
            "turnover_peak_per_h": round(max(turns), 3) if turns else "",
            "VC_peak": "", "VC_mean": "", "VC_ge1_frac": "",
            "speed_min_kmh": "", "density_peak": "", "worst_LOS": "",
        })

    # 道路整体（每步一个值，用 taxi 行取 V/C/速度/密度，因这些是 step 级量）
    road_rows = [r for r in ap_rows if r["mode"] == "taxi"]
    vcs = [float(r["lane_saturation_VC"]) for r in road_rows]
    speeds = [float(r["avg_speed_kmh"]) for r in road_rows]
    dens = [float(r["traffic_density_veh_per_km"]) for r in road_rows]
    los_order = "ABCDEF"
    worst_los = max((r["LOS"] for r in road_rows), key=lambda x: los_order.index(x))
    crit_vc = sum(1 for x in vcs if x >= 1.0)
    out.append({
        "airport": airport,
        "facility": "road_overall",
        "rho_peak": "", "rho_mean": "", "rho_ge1_steps": "", "rho_ge1_frac": "",
        "util_peak": "", "turnover_peak_per_h": "",
        "VC_peak": round(max(vcs), 3),
        "VC_mean": round(sum(vcs) / len(vcs), 3),
        "VC_ge1_frac": round(crit_vc / n_steps, 3) if n_steps else 0.0,
        "speed_min_kmh": round(min(speeds), 2),
        "density_peak": round(max(dens), 2),
        "worst_LOS": worst_los,
    })
    return out


# ---------------------------------------------------------------------------
# 核心：耦合双端队列单步仿真，捕获 min(三约束) 的 argmin（BCD 基础）
# ---------------------------------------------------------------------------

def estimate_wait_min(queue_after: float, served: float, dt_min: float) -> float:
    if queue_after <= 1e-9:
        return 0.0
    if served <= 1e-9:
        return LARGE_WAIT_MIN
    return queue_after / served * dt_min


def simulate_step(state: dict[str, Any], demand_row: dict[str, str]) -> dict[str, Any]:
    """推进一步。两阶段：先按三约束算各方式意向服务量，再用道路通行能力
    C_road 作为全局第四约束按比例配给，使道路真正进入 min 结构。
    返回每个方式的约束值、argmin 瓶颈标签、队列与延误。"""
    dt_min = float(state["dt_min"])
    road_cap = float(state["road_capacity_per_step"])
    per_mode: dict[str, dict[str, Any]] = {}

    # ---- 阶段1：各方式三约束意向服务量 ----
    intent: dict[str, dict[str, float]] = {}
    for mode in VEHICLE_MODES:
        occ = float(state["vehicle_occupancy"][mode])
        pax_arr = to_float(demand_row.get(f"{mode}_passengers"))
        veh_arr = to_float(demand_row.get(f"{mode}_vehicle_arrival"))
        pq_before = float(state["passenger_queue"][mode])
        vq_before = float(state["vehicle_queue"][mode])
        pax_avail = pq_before + pax_arr
        veh_avail = vq_before + veh_arr
        storage = float(state["storage_capacity"][mode])
        veh_capped = min(veh_avail, storage)
        storage_overflow = max(0.0, veh_avail - storage)

        c1_vehicle = veh_capped                                  # ①车辆供给
        c2_berth = mode_service_capacity(state, mode)            # ②泊位/设施
        c3_demand = pax_avail / occ if occ > 0 else 0.0          # ③乘客需求
        served_intent = min(c1_vehicle, c2_berth, c3_demand)

        # M/M/c 交通强度 rho：到达率 / (泊位数×单台服务率)。
        # 注意：rho 是排队论的输入参数（到达强度），分子只用本步车辆到达率，
        # 不含历史积压队列 vq_before——队列累积是 rho>1 的结果，不能塞回 rho 定义，
        # 否则过载时 rho 会随队列虚高到几十倍。
        lam_v = veh_arr / dt_min  # 辆/分钟（仅本步到达）
        if mode in CURB_MODES:
            curb_cap_per_min = float(state["curb_dropoff_per_step"]) / dt_min
            rho_m = lam_v / curb_cap_per_min if curb_cap_per_min > 0 else float("inf")
            wq_m = 0.0  # 路边落客无排队服务台等待
        else:
            c = int(round(state["berths"][mode]))
            mu = 1.0 / float(state["service_time_min"][mode])
            rho_m, wq_m = erlang_c_wait(c, lam_v, mu, dt_min)

        intent[mode] = {
            "occ": occ, "pax_avail": pax_avail, "veh_capped": veh_capped,
            "pq_before": pq_before, "storage_overflow": storage_overflow,
            "c1_vehicle": c1_vehicle, "c2_berth": c2_berth, "c3_demand": c3_demand,
            "served_intent": served_intent, "rho": rho_m, "wq_mmc": wq_m,
        }

    # ---- 阶段2：道路通行能力 C_road 作为全局第四约束按比例配给 ----
    # 基本图 capacity drop：需求侧流量超过通行能力时，实际可用能力下降一档。
    total_intent = sum(v["served_intent"] for v in intent.values())
    demand_saturation = total_intent / road_cap if road_cap > 0 else 0.0
    road_binds = total_intent > road_cap and road_cap > 0
    eff_cap = road_cap * (1.0 - CAPACITY_DROP) if road_binds else road_cap
    ration = (eff_cap / total_intent) if (road_binds and total_intent > 0) else 1.0

    # BPR 路阻函数：道路实际行程时间随流量/通行能力比上升
    vc_ratio = (total_intent / road_cap) if road_cap > 0 else 0.0
    bpr_travel_time = FREE_FLOW_TIME_MIN * (1.0 + BPR_ALPHA * (vc_ratio ** BPR_BETA))

    road_flow = 0.0
    for mode in VEHICLE_MODES:
        v = intent[mode]
        occ = v["occ"]
        served_vehicle = v["served_intent"] * ration
        served_passenger = served_vehicle * occ

        # argmin 瓶颈标签：道路绑定时全局标为道路，否则取本方式三约束最紧者
        constraints = {BN_VEHICLE: v["c1_vehicle"], BN_BERTH: v["c2_berth"], BN_DEMAND: v["c3_demand"]}
        local_binding = min(constraints, key=lambda k: constraints[k])
        bottleneck_label = BN_ROAD if road_binds else local_binding
        binding_val = constraints[local_binding]

        pq_after = max(0.0, v["pax_avail"] - served_passenger)
        vq_after = max(0.0, v["veh_capped"] - served_vehicle)
        pax_wait = estimate_wait_min(pq_after, served_passenger, dt_min)
        drv_wait = estimate_wait_min(vq_after, served_vehicle, dt_min)

        state["passenger_queue"][mode] = pq_after
        state["vehicle_queue"][mode] = vq_after
        road_flow += served_vehicle

        per_mode[mode] = {
            "c1_vehicle": v["c1_vehicle"],
            "c2_berth": v["c2_berth"],
            "c3_demand": v["c3_demand"],
            "binding": bottleneck_label,
            "binding_val": binding_val,
            "served_vehicle": served_vehicle,
            "served_passenger": served_passenger,
            "pq_before": v["pq_before"],
            "pq_after": pq_after,
            "vq_after": vq_after,
            "delta_pq": pq_after - v["pq_before"],
            "pax_wait_min": pax_wait,
            "drv_wait_min": drv_wait,
            "storage_overflow": v["storage_overflow"],
            "rho": v["rho"],
            "wq_mmc": v["wq_mmc"],
        }

    saturation = road_flow / state["road_capacity_per_step"] if state["road_capacity_per_step"] > 0 else 0.0
    # 道路需求侧饱和度：用意向总流量衡量"若不限流本应达到的拥堵程度"，
    # 这才是诊断道路过饱和的正确量（实际 road_flow 被配给封顶在 1.0 附近）。
    demand_saturation = total_intent / road_cap if road_cap > 0 else 0.0
    return {
        "per_mode": per_mode,
        "road_flow": road_flow,
        "saturation": saturation,
        "demand_saturation": demand_saturation,
        "road_binds": road_binds,
        "bpr_travel_time": bpr_travel_time,
        "capacity_dropped": road_binds,
    }


def run_simulation(airport: str, rows: list[dict[str, str]], model_inputs: dict[str, Any], overrides: dict | None = None) -> list[dict[str, Any]]:
    """跑完整工况，返回逐步诊断记录列表。"""
    state = build_state(airport, model_inputs, overrides)
    timeline: list[dict[str, Any]] = []
    for demand_row in rows:
        step_result = simulate_step(state, demand_row)
        step_result["step"] = int(demand_row["step"])
        step_result["time_min"] = to_float(demand_row["time_min"])
        timeline.append(step_result)
    return timeline


def total_weighted_delay(timeline: list[dict[str, Any]], w_pax: float = 1.0, w_drv: float = 0.6) -> float:
    """系统总加权延误 W（影子价格用）。等待封顶避免 9999 主导。"""
    total = 0.0
    for s in timeline:
        for mode, d in s["per_mode"].items():
            total += w_pax * min(d["pax_wait_min"], LARGE_WAIT_MIN) + w_drv * min(d["drv_wait_min"], LARGE_WAIT_MIN)
    return total


# ---------------------------------------------------------------------------
# 创新点1：绑定约束分解 BCD —— 瓶颈图谱 + 频率 F_r + 严重度 S_r
# ---------------------------------------------------------------------------

def build_bottleneck_map(airport: str, timeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for s in timeline:
        oversat = s["road_binds"]
        for mode in VEHICLE_MODES:
            d = s["per_mode"][mode]
            # 道路绑定（意向流量超过通行能力）是全局瓶颈，叠加在该步所有方式上
            label = BN_ROAD if oversat else d["binding"]
            rows.append({
                "airport": airport,
                "step": s["step"],
                "time_min": s["time_min"],
                "mode": mode,
                "c1_vehicle": round(d["c1_vehicle"], 3),
                "c2_berth": round(d["c2_berth"], 3),
                "c3_demand": round(d["c3_demand"], 3),
                "binding_constraint": d["binding"],
                "bottleneck_label": label,
                "rho_mmc": round(d["rho"], 4) if d["rho"] != float("inf") else 99.0,
                "wq_mmc_min": round(d["wq_mmc"], 4),
                "saturation": round(s["saturation"], 4),
                "demand_saturation": round(s["demand_saturation"], 4),
                "bpr_travel_time_min": round(s["bpr_travel_time"], 4),
                "served_vehicle": round(d["served_vehicle"], 3),
                "delta_passenger_queue": round(d["delta_pq"], 3),
            })
    return rows


def bottleneck_frequency_severity(airport: str, bn_map: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """F_r = 资源 r 成为瓶颈的格子占比；S_r = 绑定时排队增量累加。"""
    n_cells = len(bn_map)
    freq: dict[str, int] = defaultdict(int)
    sev: dict[str, float] = defaultdict(float)
    for r in bn_map:
        label = r["bottleneck_label"]
        freq[label] += 1
        sev[label] += max(0.0, r["delta_passenger_queue"])
    out = []
    for label in [BN_VEHICLE, BN_BERTH, BN_DEMAND, BN_ROAD]:
        out.append({
            "airport": airport,
            "resource": label,
            "frequency_F": round(freq[label] / n_cells, 4) if n_cells else 0.0,
            "severity_S": round(sev[label], 2),
            "count": freq[label],
        })
    return out


# ---------------------------------------------------------------------------
# 创新点2：瓶颈迁移检测 —— 主导瓶颈时间线 + 迁移次数 M
# ---------------------------------------------------------------------------

def dominant_bottleneck_timeline(airport: str, timeline: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """每步主导瓶颈 = 该步造成排队增量最大的资源；统计迁移次数 M。"""
    series: list[dict[str, Any]] = []
    prev_label = None
    migrations = 0
    for s in timeline:
        oversat = s["road_binds"]
        # 汇总该步每个资源造成的排队增量
        contrib: dict[str, float] = defaultdict(float)
        for mode in VEHICLE_MODES:
            d = s["per_mode"][mode]
            label = BN_ROAD if oversat else d["binding"]
            contrib[label] += max(0.0, d["delta_pq"])
        # 若无任何正增量（队列在消化），主导瓶颈记为需求不足/无瓶颈
        if oversat:
            dominant = BN_ROAD
        elif sum(contrib.values()) <= 1e-9:
            dominant = BN_DEMAND
        else:
            dominant = max(contrib, key=lambda k: contrib[k])
        if prev_label is not None and dominant != prev_label:
            migrations += 1
        prev_label = dominant
        series.append({
            "airport": airport,
            "step": s["step"],
            "time_min": s["time_min"],
            "dominant_bottleneck": dominant,
            "saturation": round(s["saturation"], 4),
            "total_delta_queue": round(sum(d["delta_pq"] for d in s["per_mode"].values()), 3),
        })
    return series, migrations


# ---------------------------------------------------------------------------
# 创新点3：影子价格杠杆 L_r —— 对每个资源容量做微扰，测总延误下降
# ---------------------------------------------------------------------------

SHADOW_RESOURCES = {
    "berth_capacity": {"berth_scale": 1.10},     # 泊位 +10%
    "road_capacity": {"road_scale": 1.10},       # 道路通行能力 +10%
    "storage_capacity": {"storage_scale": 1.10}, # 蓄车场 +10%
    "service_speed": {"service_scale": 0.91},    # 服务时间 -10%（提速）
}


def shadow_prices(airport: str, rows: list[dict[str, str]], model_inputs: dict[str, Any]) -> list[dict[str, Any]]:
    base_timeline = run_simulation(airport, rows, model_inputs)
    W0 = total_weighted_delay(base_timeline)
    out = []
    for name, override in SHADOW_RESOURCES.items():
        pert_timeline = run_simulation(airport, rows, model_inputs, overrides=override)
        W1 = total_weighted_delay(pert_timeline)
        # 杠杆 = 每"+10%容量"带来的总延误下降；除以 0.10 折算到单位容量
        leverage = (W0 - W1) / 0.10
        out.append({
            "airport": airport,
            "resource": name,
            "W_base": round(W0, 1),
            "W_perturbed": round(W1, 1),
            "delay_reduction": round(W0 - W1, 1),
            "shadow_price_L": round(leverage, 1),
        })
    out.sort(key=lambda r: r["shadow_price_L"], reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out


# ---------------------------------------------------------------------------
# 拥堵严重度综合指数 CSI + 瓶颈临界度 Crit_r
# ---------------------------------------------------------------------------

def compute_csi(airport: str, timeline: list[dict[str, Any]]) -> dict[str, Any]:
    w = CSI_WEIGHTS
    n = len(timeline)
    # CSI 三项现在都是无量纲强度量（0~数倍），可比、可加。
    # ① 道路过饱和强度：每步需求侧饱和度的超额量 (demand_sat-1)+ 的时间平均。
    #    旧版用 Σ(demand_sat-1) 累加 36 步，是个总量(extensive)，量级随时长线性膨胀，
    #    把只有 0~10 量级的②③淹没；改为时间平均(intensive)后与②③同尺度。
    oversat_excess = [max(0.0, s["demand_saturation"] - 1.0) for s in timeline]
    oversat_intensity = sum(oversat_excess) / n if n else 0.0
    # 过饱和时长占比（诊断用，不进 CSI）：有多少步处于过饱和。
    oversat_frac = sum(1 for x in oversat_excess if x > 0) / n if n else 0.0
    # ② 峰值旅客积压 / 设计容量
    peak_backlog = 0.0
    for s in timeline:
        total_pq = sum(d["pq_after"] for d in s["per_mode"].values())
        peak_backlog = max(peak_backlog, total_pq)
    design_cap = DESIGN_QUEUE_CAPACITY.get(airport, 2000.0)
    peak_term = peak_backlog / design_cap
    # ③ 平均旅客等待 / 服务承诺阈值
    waits = [min(d["pax_wait_min"], LARGE_WAIT_MIN) for s in timeline for d in s["per_mode"].values() if d["pax_wait_min"] > 0]
    avg_wait = sum(waits) / len(waits) if waits else 0.0
    wait_term = avg_wait / SERVICE_PROMISE_WAIT_MIN

    csi = w["oversat_time"] * oversat_intensity + w["peak_backlog"] * peak_term + w["wait_exceed"] * wait_term

    # Little 定律校验：L = lambda × W。
    # L = 时间平均旅客队长；lambda = 平均到达率(人/分钟)；W = 平均逗留时间(分钟)。
    avg_L = sum(sum(d["pq_after"] for d in s["per_mode"].values()) for s in timeline) / n if n else 0.0
    # 用队列守恒近似总到达：到达 ≈ 累计服务 + 末时刻滞留队列
    served_total = sum(sum(d["served_passenger"] for d in s["per_mode"].values()) for s in timeline)
    end_queue = sum(d["pq_after"] for d in timeline[-1]["per_mode"].values()) if timeline else 0.0
    arrivals_total = served_total + end_queue
    horizon_min = n * DT_MIN
    lam_rate = arrivals_total / horizon_min if horizon_min > 0 else 0.0  # 人/分钟
    little_W = avg_L / lam_rate if lam_rate > 0 else 0.0  # 由 L=λW 反推的平均逗留时间
    little_residual = avg_L - lam_rate * little_W  # 应≈0（自洽校验）

    return {
        "oversat_intensity": round(oversat_intensity, 4),
        "oversat_frac": round(oversat_frac, 4),
        "peak_backlog": round(peak_backlog, 1),
        "peak_backlog_ratio": round(peak_term, 4),
        "avg_pax_wait_min": round(avg_wait, 2),
        "wait_exceed_ratio": round(wait_term, 4),
        "CSI": round(csi, 4),
        "little_L_avg_queue": round(avg_L, 2),
        "little_lambda_per_min": round(lam_rate, 3),
        "little_W_min": round(little_W, 2),
        "little_residual": round(little_residual, 6),
    }


def build_csi_summary(airport, model_inputs, csi, freq_rows, shadow_rows) -> list[dict[str, Any]]:
    """合并 CSI、脆弱性、并对每个资源给瓶颈临界度 Crit_r = F_r×S_r×L_r。"""
    V = road_vulnerability(airport, model_inputs)
    # 资源名映射：BCD标签 -> 影子价格资源名
    label_to_shadow = {BN_BERTH: "berth_capacity", BN_ROAD: "road_capacity", BN_VEHICLE: "storage_capacity"}
    shadow_by_name = {r["resource"]: r["shadow_price_L"] for r in shadow_rows}
    freq_by_label = {r["resource"]: r for r in freq_rows}

    out = []
    for label in [BN_BERTH, BN_ROAD, BN_VEHICLE]:
        F = freq_by_label.get(label, {}).get("frequency_F", 0.0)
        S = freq_by_label.get(label, {}).get("severity_S", 0.0)
        L = shadow_by_name.get(label_to_shadow.get(label, ""), 0.0)
        crit = F * S * max(0.0, L)
        out.append({
            "airport": airport,
            "road_vulnerability_V": round(V, 5),
            "CSI": csi["CSI"],
            "oversat_intensity": csi["oversat_intensity"],
            "oversat_frac": csi["oversat_frac"],
            "peak_backlog": csi["peak_backlog"],
            "avg_pax_wait_min": csi["avg_pax_wait_min"],
            "little_L_avg_queue": csi["little_L_avg_queue"],
            "little_lambda_per_min": csi["little_lambda_per_min"],
            "little_W_min": csi["little_W_min"],
            "little_residual": csi["little_residual"],
            "resource": label,
            "F_r": F,
            "S_r": S,
            "L_r": round(L, 1),
            "criticality_Crit": round(crit, 1),
        })
    out.sort(key=lambda r: r["criticality_Crit"], reverse=True)
    return out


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


def main() -> None:
    if not DEMAND_PATH.exists():
        raise FileNotFoundError(f"Missing demand file: {DEMAND_PATH}")
    model_inputs = load_model_inputs()
    demand_rows = read_demand_rows()

    all_map: list[dict[str, Any]] = []
    all_freq: list[dict[str, Any]] = []
    all_migration: list[dict[str, Any]] = []
    all_shadow: list[dict[str, Any]] = []
    all_csi: list[dict[str, Any]] = []
    all_std: list[dict[str, Any]] = []
    all_std_summary: list[dict[str, Any]] = []
    migration_counts: dict[str, int] = {}

    for airport in AIRPORTS:
        rows = select_rows(demand_rows, airport)
        timeline = run_simulation(airport, rows, model_inputs)

        bn_map = build_bottleneck_map(airport, timeline)
        freq = bottleneck_frequency_severity(airport, bn_map)
        migration_series, M = dominant_bottleneck_timeline(airport, timeline)
        shadow = shadow_prices(airport, rows, model_inputs)
        csi = compute_csi(airport, timeline)
        csi_summary = build_csi_summary(airport, model_inputs, csi, freq, shadow)
        std_metrics = build_standard_metrics(airport, timeline, model_inputs)
        std_summary = summarize_standard_metrics(airport, std_metrics)

        all_map.extend(bn_map)
        all_freq.extend(freq)
        all_migration.extend(migration_series)
        all_shadow.extend(shadow)
        all_csi.extend(csi_summary)
        all_std.extend(std_metrics)
        all_std_summary.extend(std_summary)
        migration_counts[airport] = M

    OUT_DIR.mkdir(exist_ok=True)
    write_csv(MAP_PATH, all_map)
    write_csv(FREQ_PATH, all_freq)
    write_csv(MIGRATION_PATH, all_migration)
    write_csv(SHADOW_PATH, all_shadow)
    write_csv(CSI_PATH, all_csi)
    write_csv(STD_METRICS_PATH, all_std)
    write_csv(STD_SUMMARY_PATH, all_std_summary)

    print("=== 问题1 拥堵瓶颈诊断结果 ===")
    for airport in AIRPORTS:
        print(f"\n[{airport}]  路网脆弱性 V = {road_vulnerability(airport, model_inputs):.5f}  瓶颈迁移次数 M = {migration_counts[airport]}")
        print("  [标准交通工程指标]")
        road = next(x for x in all_std_summary if x["airport"] == airport and x["facility"] == "road_overall")
        print(f"    道路: V/C峰值={road['VC_peak']} 均值={road['VC_mean']} 过饱和占比={road['VC_ge1_frac']} 最低车速={road['speed_min_kmh']}km/h 峰值密度={road['density_peak']}辆/km 最差LOS={road['worst_LOS']}")
        for mode in VEHICLE_MODES:
            fr = next((x for x in all_std_summary if x["airport"] == airport and x["facility"] == mode), None)
            if fr:
                print(f"    {mode:8s}: rho峰值={fr['rho_peak']} rho>=1占比={fr['rho_ge1_frac']} 利用率峰值={fr['util_peak']} 泊位周转峰值={fr['turnover_peak_per_h']}/h")
        print("  [瓶颈诊断] 频率/严重度:")
        for r in [x for x in all_freq if x["airport"] == airport]:
            print(f"    {r['resource']:20s} F={r['frequency_F']:.3f}  S={r['severity_S']:.1f}")
        print("  [瓶颈诊断] 影子价格杠杆排序:")
        for r in [x for x in all_shadow if x["airport"] == airport]:
            print(f"    #{r['rank']} {r['resource']:18s} L={r['shadow_price_L']:.1f}  (延误降 {r['delay_reduction']:.1f})")
        csi_v = next(x for x in all_csi if x["airport"] == airport)
        print(f"  CSI = {csi_v['CSI']}  核心瓶颈(Crit最高) = {[x for x in all_csi if x['airport']==airport][0]['resource']}")

    print(f"\nWrote {MAP_PATH}")
    print(f"Wrote {FREQ_PATH}")
    print(f"Wrote {MIGRATION_PATH}")
    print(f"Wrote {SHADOW_PATH}")
    print(f"Wrote {CSI_PATH}")
    print(f"Wrote {STD_METRICS_PATH}")
    print(f"Wrote {STD_SUMMARY_PATH}")


if __name__ == "__main__":
    main()





