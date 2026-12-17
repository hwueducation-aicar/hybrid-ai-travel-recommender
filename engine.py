"""Deterministic big-data recommendation and itinerary engine for 5D4N Linkou-South Taiwan travel."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class TravelDatasets:
    """Container for structured CSV travel datasets."""

    transport: pd.DataFrame
    accommodations: pd.DataFrame
    food_spots: pd.DataFrame
    attractions: pd.DataFrame


def load_travel_datasets(data_dir: Path = DATA_DIR) -> TravelDatasets:
    """Load transport, accommodation, food, and attraction CSV datasets."""
    return TravelDatasets(
        transport=pd.read_csv(data_dir / "transport.csv"),
        accommodations=pd.read_csv(data_dir / "accommodations.csv"),
        food_spots=pd.read_csv(data_dir / "food_spots.csv"),
        attractions=pd.read_csv(data_dir / "attractions.csv"),
    )


def evaluate_transport(
    transport_df: pd.DataFrame,
    people: int,
    use_student_weekday_promo: bool,
    selected_modes: list[str] | None = None,
) -> pd.DataFrame:
    """Compute effective per-person transport cost after student/weekday and couple-share rules."""
    df = transport_df.copy()
    if selected_modes:
        df = df[df["mode"].isin(selected_modes)].copy()

    def calc_price(row: pd.Series) -> int:
        base = float(row["base_price_per_person"])
        # Couple-share divisor only applies if 2+ people share a vehicle/rental;
        # base_price_per_person already reflects per-person base before promo,
        # while student/weekday promo requires the promo flag.
        if not use_student_weekday_promo:
            if row["couple_share_divisor"] > 1 and people < 2:
                return round(base * 1.35)
            return round(base)
        if row["couple_share_divisor"] > 1 and people < 2:
            return round(base * 1.35 * float(row["student_weekday_discount"]))
        return round(base * float(row["student_weekday_discount"]))

    df["effective_price"] = df.apply(calc_price, axis=1)
    df["total_group_cost"] = df["effective_price"] * people
    return df


def evaluate_accommodations(
    accom_df: pd.DataFrame,
    people: int,
    use_student_weekday_promo: bool,
) -> pd.DataFrame:
    """Compute effective per-person nightly rate considering room sharing and weekday/student discounts."""
    df = accom_df.copy()

    def calc_nightly_per_person(row: pd.Series) -> int:
        room_price = float(row["base_price_per_room"])
        cap = int(row["capacity"])
        rooms_needed = (people + cap - 1) // cap
        discount = float(row["student_weekday_discount"]) if use_student_weekday_promo else 1.0
        total_nightly = room_price * rooms_needed * discount
        return round(total_nightly / people)

    df["base_per_person_night"] = (
        df["base_price_per_room"] * ((people + df["capacity"] - 1) // df["capacity"]) / people
    ).round().astype(int)
    df["effective_per_person_night"] = df.apply(calc_nightly_per_person, axis=1)
    return df


def evaluate_food(
    food_df: pd.DataFrame,
    people: int,
    enable_couple_share: bool,
) -> pd.DataFrame:
    """Compute effective per-person meal cost when 2+ travelers share dishes."""
    df = food_df.copy()
    apply_share = enable_couple_share and people >= 2
    df["effective_price"] = df.apply(
        lambda r: round(float(r["base_price_per_person"]) * (float(r["couple_share_discount"]) if apply_share else 1.0)),
        axis=1,
    )
    return df


def evaluate_attractions(
    attr_df: pd.DataFrame,
    use_student_weekday_promo: bool,
) -> pd.DataFrame:
    """Compute effective attraction ticket prices with student half-price eligibility."""
    df = attr_df.copy()
    df["effective_price"] = df.apply(
        lambda r: round(
            float(r["base_ticket_price"])
            * (float(r["student_discount"]) if use_student_weekday_promo else 1.0)
        ),
        axis=1,
    )
    return df


def _build_stay_plans(accom_eval: pd.DataFrame) -> list[dict]:
    """Construct curated 4-night accommodation sequences (台南 -> 高雄 -> 恆春/鵝鑾鼻 -> 高雄)."""
    by_id = accom_eval.set_index("id")
    templates = [
        ("ST01", "青旅高CP值全程方案", "青旅床位", ["A001", "A004", "A007", "A004"]),
        ("ST02", "轉運站輕旅+青旅混合方案", "混合平價", ["A002", "A004", "A007", "A004"]),
        ("ST03", "獨立雙人套房舒適方案", "獨立套房", ["A003", "A005", "A008", "A005"]),
        ("ST04", "景觀飯店+墾丁海景民宿", "豪華渡假", ["A003", "A006", "A009", "A006"]),
    ]
    plans = []
    for plan_id, title, tier, ids in templates:
        rows = [by_id.loc[i] for i in ids]
        base_cost = sum(int(r["base_per_person_night"]) for r in rows)
        eff_cost = sum(int(r["effective_per_person_night"]) for r in rows)
        avg_rating = sum(float(r["rating"]) for r in rows) / len(rows)
        plans.append(
            {
                "stay_id": plan_id,
                "stay_name": title,
                "stay_tier": tier,
                "night_ids": ids,
                "stay_base_cost": base_cost,
                "stay_effective_cost": eff_cost,
                "stay_rating": round(avg_rating, 2),
                "night_names": [r["name"] for r in rows],
            }
        )
    return plans


def _build_meal_plans(food_eval: pd.DataFrame) -> list[dict]:
    """Construct curated 5-day meal plans (15 slots across Day 1 to Day 5)."""
    by_id = food_eval.set_index("id")
    budget_ids = [f"F{i:03d}" for i in range(1, 16)]
    splurge_ids = [f"F{i:03d}" for i in range(1, 9)] + ["F016"] + [f"F{i:03d}" for i in range(10, 16)]

    plans = []
    for plan_id, title, style, ids in [
        ("MP01", "在地小吃合點分食線 (避開觀光高價區)", "在地小吃分食", budget_ids),
        ("MP02", "含墾丁大街餐酒館聚餐線", "含觀光餐廳", splurge_ids),
    ]:
        rows = [by_id.loc[i] for i in ids]
        plans.append(
            {
                "meal_id": plan_id,
                "meal_name": title,
                "meal_style": style,
                "food_ids": ids,
                "food_base_cost": sum(int(r["base_price_per_person"]) for r in rows),
                "food_effective_cost": sum(int(r["effective_price"]) for r in rows),
                "food_rating": round(sum(float(r["rating"]) for r in rows) / len(rows), 2),
            }
        )
    return plans


def run_hybrid_travel_engine(
    datasets: TravelDatasets,
    people: int = 2,
    budget_per_person: int = 5000,
    use_student_weekday_promo: bool = True,
    enable_couple_share: bool = True,
    selected_transport_modes: list[str] | None = None,
    selected_stay_tiers: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Execute deterministic filtering, promo/sharing cost conversion, hard budget constraints,
    and multi-criteria scoring across 5D4N Linkou-Tainan-Kaohsiung-Eluanbi travel packages.

    Returns (all_evaluated_packages, passed_packages, detail_context).
    """
    t_eval = evaluate_transport(
        datasets.transport, people, use_student_weekday_promo, selected_transport_modes
    )
    a_eval = evaluate_accommodations(datasets.accommodations, people, use_student_weekday_promo)
    f_eval = evaluate_food(datasets.food_spots, people, enable_couple_share)
    s_eval = evaluate_attractions(datasets.attractions, use_student_weekday_promo)

    stay_plans = _build_stay_plans(a_eval)
    if selected_stay_tiers:
        stay_plans = [p for p in stay_plans if p["stay_tier"] in selected_stay_tiers]

    meal_plans = _build_meal_plans(f_eval)
    ticket_base_cost = int(s_eval["base_ticket_price"].sum())
    ticket_eff_cost = int(s_eval["effective_price"].sum())

    records = []
    for _, t_row in t_eval.iterrows():
        for sp in stay_plans:
            for mp in meal_plans:
                # Avoid exploding combinations with nonsensical pairs while keeping clear benchmarks:
                # keep splurge meal plan only on T001/T004 + ST01/ST04 so comparison chart stays readable
                if mp["meal_id"] == "MP02" and not (
                    t_row["id"] in {"T001", "T004"} and sp["stay_id"] in {"ST01", "ST04"}
                ):
                    continue

                base_total = (
                    int(t_row["base_price_per_person"])
                    + sp["stay_base_cost"]
                    + mp["food_base_cost"]
                    + ticket_base_cost
                )
                eff_total = (
                    int(t_row["effective_price"])
                    + sp["stay_effective_cost"]
                    + mp["food_effective_cost"]
                    + ticket_eff_cost
                )
                avg_rating = round(
                    (float(t_row["comfort_rating"]) + sp["stay_rating"] + mp["food_rating"]) / 3.0, 2
                )
                is_within_budget = eff_total <= budget_per_person
                budget_diff = budget_per_person - eff_total

                records.append(
                    {
                        "package_id": f"{t_row['id']}-{sp['stay_id']}-{mp['meal_id']}",
                        "package_name": f"{t_row['name']} × {sp['stay_name']}",
                        "transport_id": t_row["id"],
                        "transport_name": t_row["name"],
                        "transport_mode": t_row["mode"],
                        "stay_id": sp["stay_id"],
                        "stay_name": sp["stay_name"],
                        "stay_tier": sp["stay_tier"],
                        "meal_id": mp["meal_id"],
                        "meal_name": mp["meal_name"],
                        "transport_cost": int(t_row["effective_price"]),
                        "stay_cost": sp["stay_effective_cost"],
                        "food_cost": mp["food_effective_cost"],
                        "ticket_cost": ticket_eff_cost,
                        "base_total_per_person": base_total,
                        "effective_total_per_person": eff_total,
                        "group_total_cost": eff_total * people,
                        "budget_remaining_per_person": budget_diff,
                        "within_budget": is_within_budget,
                        "avg_rating": avg_rating,
                        "popularity": int(t_row["popularity_count"]),
                        "night_ids": sp["night_ids"],
                        "food_ids": mp["food_ids"],
                        "fail_reason": (
                            "符合預算"
                            if is_within_budget
                            else f"超出每人預算 {abs(budget_diff)} 元"
                        ),
                    }
                )

    all_df = pd.DataFrame(records)
    if all_df.empty:
        return all_df, all_df.copy(), {
            "transport_eval": t_eval,
            "accom_eval": a_eval,
            "food_eval": f_eval,
            "attr_eval": s_eval,
        }

    passed_df = all_df[all_df["within_budget"]].copy()
    if not passed_df.empty:
        # Multi-criteria score: rating 45% + budget saving rate 35% + popularity 20%
        norm_rating = passed_df["avg_rating"] / 5.0
        norm_saving = (budget_per_person - passed_df["effective_total_per_person"]) / max(budget_per_person, 1)
        max_pop = max(int(passed_df["popularity"].max()), 1)
        norm_pop = passed_df["popularity"] / max_pop
        passed_df["match_score"] = ((norm_rating * 0.45 + norm_saving * 0.35 + norm_pop * 0.20) * 100).round(1)
        passed_df = passed_df.sort_values(by=["match_score", "effective_total_per_person"], ascending=[False, True])

    all_df = all_df.sort_values(by="effective_total_per_person", ascending=True)
    return all_df, passed_df, {
        "transport_eval": t_eval,
        "accom_eval": a_eval,
        "food_eval": f_eval,
        "attr_eval": s_eval,
    }


def build_five_day_itinerary(
    package_row: pd.Series,
    detail_ctx: dict,
    use_student_weekday_promo: bool,
) -> pd.DataFrame:
    """Assemble a verified day-by-day 5D4N itinerary with exact itemized transport, stay, food, and tickets."""
    accom_by_id = detail_ctx["accom_eval"].set_index("id")
    food_by_id = detail_ctx["food_eval"].set_index("id")
    attr_by_id = detail_ctx["attr_eval"].set_index("id")

    night_ids = package_row["night_ids"]
    food_ids = package_row["food_ids"]
    t_cost = int(package_row["transport_cost"])

    # Distribute the exact transport_cost across the 5 days so daily transport sums exactly to t_cost
    weights = [0.28, 0.08, 0.21, 0.17, 0.26]
    daily_t = [round(t_cost * w) for w in weights]
    daily_t[-1] += t_cost - sum(daily_t)

    day_specs = [
        {
            "day": "Day 1",
            "route": "林口 → 台北轉運站 → 台南中西區",
            "transport_detail": (
                "林口搭1210/機捷至台北 + 統聯/和欣客運至台南 + YouBike"
                if use_student_weekday_promo
                else "林口→台北→台南客運(原價) + 市區公車"
            ),
            "attractions": [attr_by_id.loc["S001"], attr_by_id.loc["S002"]],
            "foods": [food_by_id.loc[food_ids[0]], food_by_id.loc[food_ids[1]], food_by_id.loc[food_ids[2]]],
            "stay": accom_by_id.loc[night_ids[0]],
        },
        {
            "day": "Day 2",
            "route": "台南安平 → 台鐵區間 → 高雄駁二/鹽埕",
            "transport_detail": "台南公車/YouBike往返安平 + 台鐵區間車(台南→高雄) + 高雄輕軌",
            "attractions": [attr_by_id.loc["S003"], attr_by_id.loc["S004"], attr_by_id.loc["S005"]],
            "foods": [food_by_id.loc[food_ids[3]], food_by_id.loc[food_ids[4]], food_by_id.loc[food_ids[5]]],
            "stay": accom_by_id.loc[night_ids[1]],
        },
        {
            "day": "Day 3",
            "route": "高雄 → 恆春古城 → 鵝鑾鼻燈塔 → 最南點",
            "transport_detail": (
                "9189墾丁快線/9188客運南下 + 恆春租機車雙載均攤"
                if package_row["transport_id"] in {"T002", "T005"}
                else "9189墾丁快線/9188客運南下 + 墾丁街車101往返鵝鑾鼻"
            ),
            "attractions": [attr_by_id.loc["S006"], attr_by_id.loc["S007"]],
            "foods": [food_by_id.loc[food_ids[6]], food_by_id.loc[food_ids[7]], food_by_id.loc[food_ids[8]]],
            "stay": accom_by_id.loc[night_ids[2]],
        },
        {
            "day": "Day 4",
            "route": "恆春南灣 → 返回高雄 → 旗津渡輪 & 瑞豐夜市",
            "transport_detail": "南灣接駁/街車 + 客運北返高雄 + 高雄捷運",
            "attractions": [attr_by_id.loc["S008"], attr_by_id.loc["S009"]],
            "foods": [food_by_id.loc[food_ids[9]], food_by_id.loc[food_ids[10]], food_by_id.loc[food_ids[11]]],
            "stay": accom_by_id.loc[night_ids[3]],
        },
        {
            "day": "Day 5",
            "route": "高雄蓮池潭 → 國道客運北返 → 林口",
            "transport_detail": "高雄捷運往返左營蓮池潭 + 國道客運(高雄→台北) + 1210/機捷返林口",
            "attractions": [attr_by_id.loc["S010"]],
            "foods": [food_by_id.loc[food_ids[12]], food_by_id.loc[food_ids[13]], food_by_id.loc[food_ids[14]]],
            "stay": None,
        },
    ]

    rows = []
    for idx, spec in enumerate(day_specs):
        attr_names = "、".join(a["name"] for a in spec["attractions"])
        ticket_cost = sum(int(a["effective_price"]) for a in spec["attractions"])
        food_desc = " / ".join(f"{f['meal_slot'].replace(spec['day'], '').strip()}：{f['name']}({int(f['effective_price'])}元)" for f in spec["foods"])
        food_cost = sum(int(f["effective_price"]) for f in spec["foods"])
        stay_name = spec["stay"]["name"] if spec["stay"] is not None else "溫暖的家（林口返抵）"
        stay_cost = int(spec["stay"]["effective_per_person_night"]) if spec["stay"] is not None else 0
        t_day = daily_t[idx]
        day_total = t_day + ticket_cost + food_cost + stay_cost

        rows.append(
            {
                "天數": spec["day"],
                "移動路線": spec["route"],
                "重點景點": attr_names,
                "交通安排": spec["transport_detail"],
                "交通費(人)": t_day,
                "餐飲建議(兩人分食均消)": food_desc,
                "餐飲費(人)": food_cost,
                "住宿建議": stay_name,
                "住宿費(人)": stay_cost,
                "門票/渡輪(人)": ticket_cost,
                "當日每人小計": day_total,
            }
        )

    return pd.DataFrame(rows)
