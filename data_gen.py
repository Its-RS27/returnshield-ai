import csv
import random
from datetime import datetime, timedelta


SEED = 2026
ROW_COUNT = 2000
OUTPUT_FILE = "returns_data.csv"

FIELDNAMES = [
    "return_id",
    "timestamp",
    "category",
    "item_value_inr",
    "return_reason",
    "customer_note",
    "inspection_mins",
    "refurb_mins",
    "true_disposition",
]

CATEGORIES = ["Electronics", "Apparel", "Home & Kitchen", "Footwear"]
REASONS = [
    "Size Issue",
    "Damaged Box",
    "Defective Item",
    "Changed Mind",
    "Wrong Item Sent",
]


def round_money(value):
    return round(value, 2)


def choose_disposition(reason, category, rng):
    roll = rng.random()

    if reason == "Defective Item":
        if roll < 0.32:
            return "Refurbish"
        if roll < 0.58:
            return "Restock"
        if roll < 0.82:
            return "Liquidate"
        return "Scrap"

    if reason == "Damaged Box":
        if roll < 0.68:
            return "Restock"
        if roll < 0.86:
            return "Refurbish"
        if roll < 0.96:
            return "Liquidate"
        return "Scrap"

    if reason == "Size Issue":
        if roll < 0.72:
            return "Restock"
        if roll < 0.90:
            return "Liquidate"
        if roll < 0.97:
            return "Refurbish"
        return "Scrap"

    if reason == "Wrong Item Sent":
        if roll < 0.82:
            return "Restock"
        if roll < 0.94:
            return "Liquidate"
        if roll < 0.99:
            return "Refurbish"
        return "Scrap"

    # Changed Mind
    if roll < 0.78:
        return "Restock"
    if roll < 0.90:
        return "Liquidate"
    if roll < 0.98:
        return "Refurbish"
    return "Scrap"


def choose_item_value(category, rng):
    ranges = {
        "Electronics": (1200, 25000),
        "Apparel": (500, 6500),
        "Home & Kitchen": (700, 12000),
        "Footwear": (600, 9000),
    }
    low, high = ranges[category]
    if rng.random() < 0.12:
        return round_money(rng.uniform(low, high * 0.25))
    return round_money(rng.uniform(low, high))


def customer_note(reason, category, disposition, rng):
    if reason == "Damaged Box":
        options = [
            "Outer carton torn, seal unbroken",
            "Shipping box crushed at one corner",
            "Package arrived with a dented outer box",
            "Carton was wet, but the product bag is sealed",
            "Outer sleeve is damaged; item appears untouched",
        ]
        if disposition == "Restock":
            options += ["Outer packaging damaged, inner item still sealed"]
        elif disposition == "Refurbish":
            options += ["Box damaged and repacking will be needed"]
        elif disposition in ("Liquidate", "Scrap"):
            options += [
                "Crushed carton with visible impact marks",
                "Packaging severely split during delivery",
            ]
        return rng.choice(options)

    if reason == "Defective Item":
        if category == "Electronics":
            options = [
                "Screen flickers on boot",
                "Battery drains completely overnight",
                "Device will not power on after charging",
                "No sound comes from the left speaker",
                "Camera freezes whenever it is opened",
            ]
        elif category == "Home & Kitchen":
            options = [
                "Motor stops after a few minutes",
                "Heating element does not warm up",
                "Switch is loose and unit will not start",
                "Water pump makes a loud grinding noise",
                "Control panel shows an error code",
            ]
        elif category == "Apparel":
            options = [
                "Zipper teeth are loose and split open",
                "Seam came undone after the first wash",
                "Fabric has a small tear near the hem",
                "Missing button and loose thread at the cuff",
            ]
        else:
            options = [
                "Right shoe squeaks with every step",
                "Sole is peeling away from the upper",
                "Shoelace eyelet has come loose",
                "Heel lining rubbed through after one use",
            ]
        if disposition == "Restock":
            options += ["Issue only appeared after I opened the box"]
        elif disposition == "Liquidate":
            options += ["Defect could not be cleared during basic testing"]
        elif disposition == "Scrap":
            options += ["Unit has severe damage and is unsafe to resell"]
        return rng.choice(options)

    if reason == "Size Issue":
        if category in ("Apparel", "Footwear"):
            options = [
                "Ordered M, fits like S",
                "Size L is too tight across the shoulders",
                "Usually wear 9, but this pair felt half a size small",
                "Ordered XL, the sleeves are much too short",
                "The item was labeled 42 but fit closer to 40",
            ]
        else:
            options = [
                "The dimensions are smaller than described",
                "Item was too bulky for the space I planned",
                "Did not fit in the cabinet opening",
            ]
        if disposition == "Liquidate":
            options += ["Tried on and the size mismatch is outside policy"]
        elif disposition == "Refurbish":
            options += ["Needs resizing or a minor alteration before resale"]
        elif disposition == "Scrap":
            options += ["Fabric and labels are damaged beyond repair"]
        return rng.choice(options)

    if reason == "Wrong Item Sent":
        options = [
            "Received blue instead of black",
            "Wrong model was in the package",
            "Ordered size M but received size XL",
            "The item delivered was completely different",
            "SKU on the parcel does not match my order",
        ]
        if disposition == "Refurbish":
            options += ["Wrong item received, but needs reboxing before restocking"]
        elif disposition == "Liquidate":
            options += ["Correct outer label missing, so it cannot go to regular stock"]
        return rng.choice(options)

    options = [
        "Changed my mind and no longer need this item",
        "Ordered for a gift but chose a different present",
        "Returned after opening, but I no longer want it",
        "Found the same item for less elsewhere",
        "It did not suit my requirements",
    ]
    if disposition == "Restock":
        options += ["Item is unused and all accessories are included"]
    elif disposition == "Refurbish":
        options += ["Packaging was opened and needs cleaning and reboxing"]
    elif disposition == "Liquidate":
        options += ["Seasonal item, now unsuitable for standard stock"]
    else:
        options += ["Cosmetic damage appeared after the return shipment"]
    return rng.choice(options)


def processing_times(disposition, reason, rng):
    if disposition == "Restock":
        inspection = rng.uniform(4.0, 12.0)
        refurb = 0.0
    elif disposition == "Refurbish":
        inspection = rng.uniform(12.0, 28.0)
        refurb = rng.uniform(18.0, 55.0)
        if reason == "Damaged Box":
            refurb = rng.uniform(8.0, 25.0)
    elif disposition == "Liquidate":
        inspection = rng.uniform(7.0, 20.0)
        refurb = 0.0
    else:
        inspection = rng.uniform(10.0, 25.0)
        refurb = 0.0

    return round(inspection, 1), round(refurb, 1)


def main():
    rng = random.Random(SEED)
    end = datetime.now().replace(microsecond=0)
    start = end - timedelta(days=30)
    total_seconds = int((end - start).total_seconds())

    with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
        writer.writeheader()

        for index in range(ROW_COUNT):
            return_id = f"RET-{1001 + index}"
            category = rng.choice(CATEGORIES)

            reason_weights = {
                "Electronics": [0.10, 0.12, 0.38, 0.26, 0.14],
                "Apparel": [0.38, 0.10, 0.14, 0.30, 0.08],
                "Home & Kitchen": [0.12, 0.15, 0.30, 0.32, 0.11],
                "Footwear": [0.40, 0.10, 0.18, 0.25, 0.07],
            }[category]
            reason = rng.choices(REASONS, weights=reason_weights, k=1)[0]

            disposition = choose_disposition(reason, category, rng)
            note = customer_note(reason, category, disposition, rng)
            inspection_mins, refurb_mins = processing_times(
                disposition, reason, rng
            )

            timestamp = start + timedelta(seconds=rng.randint(0, total_seconds))
            writer.writerow(
                {
                    "return_id": return_id,
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "category": category,
                    "item_value_inr": choose_item_value(category, rng),
                    "return_reason": reason,
                    "customer_note": note,
                    "inspection_mins": inspection_mins,
                    "refurb_mins": refurb_mins,
                    "true_disposition": disposition,
                }
            )


if __name__ == "__main__":
    main()
