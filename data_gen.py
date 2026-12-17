import csv
import random
from datetime import datetime, timedelta
from pathlib import Path


SEED = 2026
ROW_COUNT = 2000
OUTPUT_FILE = Path(__file__).with_name("returns_data.csv")

# Reported benchmarks are calibration references, not claims about the generated
# 2,000-row sample. ClickPost FY26 reports COD RTO 37.51% vs prepaid 5.28%;
# its blended city-tier comparison is Metro 6.6% through Tier 3+ 12.0%.
# These separate cuts have different denominators, so city-tier rates are not
# multiplied into the payment-mode rates.
CLICKPOST_COD_RTO_RATE = 0.3751
CLICKPOST_PREPAID_RTO_RATE = 0.0528
# Unicommerce's reported Fashion customer-return range is 20–25%; the
# deterministic generator uses its midpoint only for Fashion customer-return
# propensity. It does not impute a customer-return rate for other categories.
UNICOMMERCE_FASHION_RETURN_RANGE = (0.20, 0.25)
FASHION_RETURN_PROPENSITY = sum(UNICOMMERCE_FASHION_RETURN_RANGE) / 2

# Other requested references are recorded here, but are not used to invent a
# population rate: Unicommerce FY23/FY26 reverse-logistics cost is 5–7% of
# order value (a cost share); Meesho H1 FY26 undelivered rates are 24.15% COD
# and 3.61% prepaid (not RTO); ClickPost NDR first-failure ranges are COD
# refusal 28–38%, address 18–26%, unreachable 14–20%, and fake 6–12%;
# Grant Thornton Bharat Oct 2026 estimates festive apparel returns at 25–30%.
# GoKwik's ₹200–₹250 RTO loss on a ₹1,000 order is represented as a row-level
# loss of 20–25% of item value. The city-tier ClickPost comparison (Metro 6.6%
# to Tier 3+ 12.0%) is reported separately because it cannot be combined with
# the payment-mode rates without a common source denominator.

# The 60/40 payment mix, category mix, tier mix, item weights/values, and
# processing-time distributions below are synthetic sampling assumptions, not
# verified market benchmarks. They are intentionally kept separate from the
# intervention assumptions in the dashboard.
PAYMENT_MODE_WEIGHTS = {"COD": 0.60, "Prepaid": 0.40}
CATEGORY_WEIGHTS = {
    "Fashion & Apparel": 0.32,
    "Footwear": 0.16,
    "Home & Kitchen": 0.16,
    "Electronics & Accessories": 0.16,
    "Beauty & Personal Care": 0.10,
    "Books & FMCG": 0.10,
}
CITY_TIER_WEIGHTS = {
    "Metro": 0.30,
    "Tier 1": 0.25,
    "Tier 2": 0.25,
    "Tier 3+": 0.20,
}

FIELDNAMES = [
    "return_id",
    "timestamp",
    "flow_type",
    "category",
    "payment_mode",
    "city_tier",
    "return_reason",
    "customer_note",
    "item_value_inr",
    "unit_weight_kg",
    "origin_state",
    "destination_state",
    "origin_distance_km",
    "condition_grade",
    "is_compact_eligible",
    "is_festive_eligible",
    "is_b2b_eligible",
    "base_cycle_cost_inr",
    "rto_loss_inr",
    "receiving_min",
    "inspection_min",
    "refurbish_min",
    "dispatch_min",
    "disposition",
]

CATEGORIES = tuple(CATEGORY_WEIGHTS)
REASONS = (
    "COD Refusal",
    "Address / Unreachable",
    "Fit / Size Mismatch",
    "Defect / Damage",
    "Wardrobing / Occasion",
    "Other",
)
INDIAN_STATES = (
    "Andhra Pradesh",
    "Assam",
    "Bihar",
    "Delhi",
    "Gujarat",
    "Haryana",
    "Karnataka",
    "Kerala",
    "Madhya Pradesh",
    "Maharashtra",
    "Odisha",
    "Punjab",
    "Rajasthan",
    "Tamil Nadu",
    "Telangana",
    "Uttar Pradesh",
    "West Bengal",
)

ITEM_VALUE_RANGES = {
    "Fashion & Apparel": (500, 6500),
    "Footwear": (600, 9000),
    "Home & Kitchen": (700, 12000),
    "Electronics & Accessories": (1200, 25000),
    "Beauty & Personal Care": (250, 6000),
    "Books & FMCG": (100, 4000),
}


def round_money(value):
    return round(value, 2)


def choose_flow_type(category, payment_mode, rng):
    """Choose a reverse-flow type from the source-rate event propensities."""
    rto_propensity = (
        CLICKPOST_COD_RTO_RATE
        if payment_mode == "COD"
        else CLICKPOST_PREPAID_RTO_RATE
    )
    customer_return_propensity = (
        FASHION_RETURN_PROPENSITY if category == "Fashion & Apparel" else 0.0
    )
    if customer_return_propensity == 0:
        return "RTO"

    return (
        "RTO"
        if rng.random() * (rto_propensity + customer_return_propensity)
        < rto_propensity
        else "Customer Return"
    )


def choose_return_reason(flow_type, payment_mode, category, rng):
    if flow_type == "RTO":
        if payment_mode == "COD":
            # ClickPost NDR first-failure ranges: COD refusal 28–38%,
            # address 18–26%, unreachable 14–20%, and fake 6–12%.
            # The required CSV schema combines address/unreachable and maps
            # fake/other NDR reasons into "Other".
            return rng.choices(
                ("COD Refusal", "Address / Unreachable", "Other"),
                weights=(0.33, 0.38, 0.29),
                k=1,
            )[0]
        return rng.choices(
            ("Address / Unreachable", "Other"),
            weights=(0.55, 0.45),
            k=1,
        )[0]

    if category in ("Fashion & Apparel", "Footwear"):
        return rng.choices(
            ("Fit / Size Mismatch", "Wardrobing / Occasion", "Other"),
            weights=(0.55, 0.25, 0.20),
            k=1,
        )[0]
    return rng.choices(
        ("Defect / Damage", "Other"),
        weights=(0.45, 0.55),
        k=1,
    )[0]


def choose_disposition(flow_type, reason, category, rng):
    if flow_type == "RTO":
        return rng.choices(
            ("Restock", "Liquidate", "Scrap"),
            weights=(0.90, 0.08, 0.02),
            k=1,
        )[0]

    if reason == "Defect / Damage":
        weights = (0.10, 0.55, 0.22, 0.13)
    elif reason == "Fit / Size Mismatch":
        weights = (0.70, 0.08, 0.18, 0.04)
    elif reason == "Wardrobing / Occasion":
        weights = (0.78, 0.04, 0.16, 0.02)
    else:
        weights = (0.70, 0.12, 0.15, 0.03)
    return rng.choices(
        ("Restock", "Refurbish", "Liquidate", "Scrap"),
        weights=weights,
        k=1,
    )[0]


def choose_customer_note(flow_type, reason, category, disposition, rng):
    if flow_type == "RTO":
        return rng.choice(
            (
                "Undelivered parcel returned sealed after delivery attempt",
                "Recipient declined the COD parcel; factory seal intact",
                "Address could not be verified; package is unopened",
                "Customer unreachable; shipment returned without delivery",
            )
        )
    if reason == "Fit / Size Mismatch":
        return rng.choice(
            (
                "Ordered M, fits like S",
                "The size is too tight across the shoulders",
                "The footwear feels half a size small",
                "The fit did not match the size guide",
            )
        )
    if reason == "Defect / Damage":
        return rng.choice(
            (
                "Product arrived with a visible crack",
                "The item stopped working after opening",
                "Outer box is crushed and the product is damaged",
                "A part is missing from the package",
            )
        )
    if reason == "Wardrobing / Occasion":
        return rng.choice(
            (
                "Worn once for an event and no longer needed",
                "The occasion has passed and I would like to return it",
                "Used for a short event; tags are no longer attached",
            )
        )
    if reason == "COD Refusal":
        return "Customer refused cash-on-delivery parcel; seal unbroken"
    if disposition == "Restock":
        return "Item is unused and all accessories are included"
    if disposition == "Refurbish":
        return "Opened packaging needs cleaning and repacking"
    if category == "Books & FMCG":
        return "The item did not meet my expectations"
    return "I no longer need this item"


def choose_item_value(category, rng):
    low, high = ITEM_VALUE_RANGES[category]
    return round_money(rng.uniform(low, high))


def choose_processing_times(flow_type, disposition, rng):
    receiving = rng.uniform(1.5, 4.0)
    dispatch = rng.uniform(1.5, 5.0)
    if flow_type == "RTO":
        inspection = rng.uniform(2.0, 7.0)
        refurbish = 0.0
    else:
        inspection = rng.uniform(5.0, 22.0)
        refurbish = (
            rng.uniform(15.0, 50.0)
            if disposition == "Refurbish"
            else 0.0
        )
    return tuple(round(value, 1) for value in (receiving, inspection, refurbish, dispatch))


def generate_rows(seed=SEED, row_count=ROW_COUNT):
    rng = random.Random(seed)
    end = datetime(2026, 12, 17)
    start = end - timedelta(days=30)
    total_seconds = int((end - start).total_seconds())
    rows = []

    for index in range(row_count):
        category = rng.choices(
            CATEGORIES,
            weights=[CATEGORY_WEIGHTS[name] for name in CATEGORIES],
            k=1,
        )[0]
        payment_mode = rng.choices(
            tuple(PAYMENT_MODE_WEIGHTS),
            weights=list(PAYMENT_MODE_WEIGHTS.values()),
            k=1,
        )[0]
        city_tier = rng.choices(
            tuple(CITY_TIER_WEIGHTS),
            weights=list(CITY_TIER_WEIGHTS.values()),
            k=1,
        )[0]
        flow_type = choose_flow_type(category, payment_mode, rng)
        reason = choose_return_reason(flow_type, payment_mode, category, rng)
        disposition = choose_disposition(flow_type, reason, category, rng)
        value = choose_item_value(category, rng)
        weight = round(rng.uniform(0.1, 15.0), 2)
        origin_state = rng.choice(INDIAN_STATES)
        destination_state = rng.choice(
            [state for state in INDIAN_STATES if state != origin_state]
        )
        distance = round(rng.uniform(50.0, 1800.0), 1)
        grade = (
            "A"
            if flow_type == "RTO"
            else rng.choices(("A", "B", "C"), weights=(0.45, 0.40, 0.15), k=1)[0]
        )
        compact_category = category in (
            "Electronics & Accessories",
            "Home & Kitchen",
            "Books & FMCG",
        )
        is_compact_eligible = flow_type == "RTO" or (
            compact_category and weight <= 2.5
        )
        is_festive_eligible = (
            category in ("Fashion & Apparel", "Footwear") and value > 800
        )
        is_b2b_eligible = (
            origin_state != destination_state and grade == "A" and distance >= 500
        )
        receiving, inspection, refurbish, dispatch = choose_processing_times(
            flow_type, disposition, rng
        )

        rows.append(
            {
                "return_id": f"RET-{1001 + index}",
                "timestamp": (
                    start + timedelta(seconds=rng.randint(0, total_seconds))
                ).strftime("%Y-%m-%d %H:%M:%S"),
                "flow_type": flow_type,
                "category": category,
                "payment_mode": payment_mode,
                "city_tier": city_tier,
                "return_reason": reason,
                "customer_note": choose_customer_note(
                    flow_type, reason, category, disposition, rng
                ),
                "item_value_inr": value,
                "unit_weight_kg": weight,
                "origin_state": origin_state,
                "destination_state": destination_state,
                "origin_distance_km": distance,
                "condition_grade": grade,
                "is_compact_eligible": is_compact_eligible,
                "is_festive_eligible": is_festive_eligible,
                "is_b2b_eligible": is_b2b_eligible,
                "base_cycle_cost_inr": round_money(rng.uniform(200.0, 350.0)),
                "rto_loss_inr": (
                    round_money(value * rng.uniform(0.20, 0.25))
                    if flow_type == "RTO"
                    else ""
                ),
                "receiving_min": receiving,
                "inspection_min": inspection,
                "refurbish_min": refurbish,
                "dispatch_min": dispatch,
                "disposition": disposition,
            }
        )

    return rows


def main():
    rows = generate_rows()
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
