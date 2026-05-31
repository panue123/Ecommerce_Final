"""
Dataset generator v3 - Stage-based journey templates.

Architecture:
- Each session follows a JOURNEY TEMPLATE (ordered stages)
- 80% actions follow template, 20% contextual noise
- Hard constraints: no share/rate before purchase, no remove before add_to_cart
- 5 user segments with intent probability distributions
- Exports: action_distribution.csv, session_intent_distribution.csv,
           transition_matrix.csv, journey_samples.txt,
           invalid_transition_report.json, dataset_profile.json
"""
from __future__ import annotations
import csv, json, random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

# ── Actions ────────────────────────────────────────────────────────────────────
ACTIONS = [
    "search",           # 0
    "view",             # 1
    "add_to_cart",      # 2
    "purchase",         # 3
    "rate_product",     # 4
    "wishlist",         # 5
    "remove_from_cart", # 6
    "click",            # 7
    "compare",          # 8
    "share",            # 9
]

# ── Journey templates (ordered stage lists) ────────────────────────────────────
# Each stage is a list of possible actions at that position.
# The generator picks one action per stage, then optionally inserts noise.

JOURNEY_TEMPLATES = {
    "browse": [
        ["search"],
        ["click", "view"],
        ["view", "click"],
        ["view", "compare"],
        ["wishlist", "view", "search"],
    ],
    "compare": [
        ["search"],
        ["click", "view"],
        ["view"],
        ["compare"],
        ["view", "compare"],
        ["compare", "view"],
        ["wishlist", "add_to_cart"],
    ],
    "buy": [
        ["search"],
        ["click", "view"],
        ["view"],
        ["compare", "view"],
        ["add_to_cart"],
        ["purchase"],
        ["rate_product", "share"],
    ],
    "abandon": [
        ["search"],
        ["click", "view"],
        ["view"],
        ["add_to_cart"],
        ["remove_from_cart"],
        ["search", "view"],
    ],
    "review_share": [
        ["purchase"],
        ["rate_product"],
        ["share"],
        ["search", "view"],
    ],
}

# Noise actions allowed per stage context (must be semantically valid)
NOISE_POOL = {
    "browse":       ["view", "click", "search", "compare", "wishlist"],
    "compare":      ["view", "click", "compare", "wishlist", "search"],
    "buy":          ["view", "click", "compare", "add_to_cart"],
    "abandon":      ["view", "click", "search", "compare"],
    "review_share": ["view", "search", "share"],
}

# ── User segments ──────────────────────────────────────────────────────────────
SEGMENTS = {
    "casual_browser": {"browse": 0.60, "compare": 0.20, "buy": 0.08, "abandon": 0.10, "review_share": 0.02},
    "deal_hunter":    {"browse": 0.15, "compare": 0.30, "buy": 0.15, "abandon": 0.35, "review_share": 0.05},
    "comparer":       {"browse": 0.15, "compare": 0.50, "buy": 0.20, "abandon": 0.10, "review_share": 0.05},
    "loyal_buyer":    {"browse": 0.10, "compare": 0.15, "buy": 0.50, "abandon": 0.05, "review_share": 0.20},
    "reviewer":       {"browse": 0.10, "compare": 0.10, "buy": 0.25, "abandon": 0.05, "review_share": 0.50},
}
SEGMENT_LIST = list(SEGMENTS.keys())

CATEGORIES = ["Books", "Electronics", "Clothing", "Home", "Sports", "Beauty", "Toys", "Food"]
SUB_CATEGORIES = {
    "Books":       ["Fiction", "Non-Fiction", "Science", "History", "Children"],
    "Electronics": ["Phones", "Laptops", "Tablets", "Accessories", "Audio"],
    "Clothing":    ["Men", "Women", "Kids", "Shoes", "Bags"],
    "Home":        ["Furniture", "Kitchen", "Decor", "Garden", "Lighting"],
    "Sports":      ["Fitness", "Outdoor", "Team Sports", "Water Sports", "Cycling"],
    "Beauty":      ["Skincare", "Makeup", "Haircare", "Fragrance", "Tools"],
    "Toys":        ["Action", "Educational", "Outdoor", "Puzzles", "Dolls"],
    "Food":        ["Snacks", "Beverages", "Organic", "Frozen", "Bakery"],
}
DEVICES = ["mobile", "desktop", "tablet"]
SOURCES = ["organic", "email", "social", "paid_ad", "referral"]
PRICE_RANGES = {
    "Books": (5.0, 60.0), "Electronics": (20.0, 1500.0), "Clothing": (10.0, 300.0),
    "Home": (15.0, 800.0), "Sports": (10.0, 500.0), "Beauty": (5.0, 200.0),
    "Toys": (5.0, 150.0), "Food": (2.0, 50.0),
}


def _pick_intent(rng: random.Random, segment: str) -> str:
    intents = list(SEGMENTS[segment].keys())
    weights = list(SEGMENTS[segment].values())
    return rng.choices(intents, weights=weights, k=1)[0]


def _safe_action(action: str, has_purchase: bool, has_add_to_cart: bool) -> str:
    """Enforce hard constraints on any action."""
    if action == "rate_product" and not has_purchase:
        return "view"
    if action == "share" and not has_purchase:
        return "view"
    if action == "remove_from_cart" and not has_add_to_cart:
        return "view"
    return action


def _build_session_actions(rng: random.Random, intent: str, noise_ratio: float = 0.20) -> list[str]:
    """
    Build action sequence from journey template.
    - Follow template stages in order
    - Insert noise actions between stages with probability noise_ratio
    - Repeat middle stages 1-2 times for realism
    - Hard constraints enforced at every insertion point
    """
    template = JOURNEY_TEMPLATES[intent]
    noise_pool = NOISE_POOL[intent]
    actions: list[str] = []
    has_purchase = False
    has_add_to_cart = False

    def _append(a: str) -> None:
        nonlocal has_purchase, has_add_to_cart
        a = _safe_action(a, has_purchase, has_add_to_cart)
        actions.append(a)
        if a == "purchase":
            has_purchase = True
        if a == "add_to_cart":
            has_add_to_cart = True

    for stage_idx, stage_options in enumerate(template):
        _append(rng.choice(stage_options))

        # Repeat middle stages for realism
        if 0 < stage_idx < len(template) - 1:
            for _ in range(rng.randint(0, 2)):
                _append(rng.choice(stage_options))

        # Insert noise after stage (not after last)
        if stage_idx < len(template) - 1 and rng.random() < noise_ratio:
            # Filter noise pool to only safe actions given current state
            safe_noise = [
                a for a in noise_pool
                if _safe_action(a, has_purchase, has_add_to_cart) == a
            ]
            if safe_noise:
                _append(rng.choice(safe_noise))

    return actions


def generate(seed: int = 42, n_users: int = 5000) -> list[dict]:
    rng = random.Random(seed)
    base_time = datetime(2025, 1, 1, 8, 0, 0)
    rows: list[dict] = []
    session_counter = 1

    for user_id in range(1, n_users + 1):
        segment = rng.choice(SEGMENT_LIST)
        pref_category = rng.choice(CATEGORIES)
        device = rng.choice(DEVICES)
        source = rng.choice(SOURCES)
        n_sessions = rng.randint(2, 5)
        user_start = base_time + timedelta(days=rng.randint(0, 120), minutes=rng.randint(0, 240))

        for s_idx in range(n_sessions):
            session_id = session_counter
            session_counter += 1
            intent = _pick_intent(rng, segment)
            category = pref_category if rng.random() < 0.80 else rng.choice(CATEGORIES)
            cart_value = 0.0
            session_time = user_start + timedelta(hours=s_idx * rng.randint(2, 24))

            session_actions = _build_session_actions(rng, intent)

            cumulative_secs = 0
            for step, action in enumerate(session_actions, start=1):
                cumulative_secs += rng.randint(10, 120)
                sub_cat = rng.choice(SUB_CATEGORIES[category])
                product_id = rng.randint(1, 5000)
                price_lo, price_hi = PRICE_RANGES[category]
                price = round(rng.uniform(price_lo, price_hi), 2)
                rating = round(rng.uniform(1.0, 5.0), 1) if action in ("rate_product", "view", "purchase") else 0.0
                dwell_time = rng.randint(5, 300)

                if action == "add_to_cart":
                    cart_value = round(cart_value + price, 2)
                elif action == "remove_from_cart":
                    cart_value = round(max(0.0, cart_value - price), 2)
                elif action == "purchase":
                    cart_value = 0.0

                event_time = (session_time + timedelta(seconds=cumulative_secs)).isoformat()

                rows.append({
                    "user_id": user_id,
                    "session_id": session_id,
                    "step": step,
                    "product_id": product_id,
                    "category": category,
                    "sub_category": sub_cat,
                    "action": action,
                    "timestamp": event_time,
                    "price": price,
                    "rating": rating,
                    "cart_value": cart_value,
                    "dwell_time": dwell_time,
                    "device": device,
                    "source": source,
                    "intent": intent,
                    "segment": segment,
                })

    rows.sort(key=lambda r: (r["user_id"], r["timestamp"]))
    return rows


def _build_transition_matrix(rows: list[dict]) -> dict:
    """Count actual transitions in generated data."""
    counts = defaultdict(lambda: defaultdict(int))
    by_session = defaultdict(list)
    for r in rows:
        by_session[r["session_id"]].append(r["action"])
    for actions in by_session.values():
        for i in range(len(actions) - 1):
            counts[actions[i]][actions[i + 1]] += 1
    return {src: dict(dst) for src, dst in counts.items()}


def _validate_constraints(rows: list[dict]) -> dict:
    """Check hard constraint violations."""
    by_session = defaultdict(list)
    for r in rows:
        by_session[r["session_id"]].append(r["action"])

    share_before_purchase = 0
    rate_before_purchase = 0
    remove_before_cart = 0

    for actions in by_session.values():
        has_purchase = False
        has_cart = False
        for a in actions:
            if a == "purchase":
                has_purchase = True
                has_cart = True
            if a == "add_to_cart":
                has_cart = True
            if a == "share" and not has_purchase:
                share_before_purchase += 1
            if a == "rate_product" and not has_purchase:
                rate_before_purchase += 1
            if a == "remove_from_cart" and not has_cart:
                remove_before_cart += 1

    return {
        "share_before_purchase": share_before_purchase,
        "rate_before_purchase": rate_before_purchase,
        "remove_before_cart": remove_before_cart,
        "total_sessions": len(by_session),
    }


def _journey_samples(rows: list[dict], n: int = 30) -> list[str]:
    """Return first n sessions as readable journey strings."""
    by_session = defaultdict(list)
    for r in rows:
        by_session[r["session_id"]].append(r)
    lines = []
    for sid, session_rows in list(by_session.items())[:n]:
        intent = session_rows[0].get("intent", "?")
        segment = session_rows[0].get("segment", "?")
        actions = [r["action"] for r in session_rows]
        lines.append(f"session={sid}  intent={intent}  segment={segment}")
        lines.append("  " + " -> ".join(actions))
        lines.append("")
    return lines


def save(rows: list[dict], data_dir: Path) -> dict[str, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "user_id", "session_id", "step", "product_id", "category", "sub_category",
        "action", "timestamp", "price", "rating", "cart_value", "dwell_time",
        "device", "source", "intent", "segment",
    ]

    # Main CSV
    csv_path = data_dir / "data_user5000.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows)

    # Sample
    sample_path = data_dir / "data_user5000_sample20.csv"
    with sample_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader(); writer.writerows(rows[:20])

    # Action distribution
    dist = dict(Counter(r["action"] for r in rows))
    total = sum(dist.values())
    dist_path = data_dir / "action_distribution.csv"
    with dist_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["action", "count", "pct"])
        writer.writeheader()
        for action, count in sorted(dist.items(), key=lambda x: -x[1]):
            writer.writerow({"action": action, "count": count, "pct": round(count / total * 100, 2)})

    # Session intent distribution
    intent_dist = dict(Counter(r["intent"] for r in rows if r["step"] == 1))
    intent_path = data_dir / "session_intent_distribution.csv"
    with intent_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["intent", "sessions", "pct"])
        writer.writeheader()
        total_sessions = sum(intent_dist.values())
        for intent, count in sorted(intent_dist.items(), key=lambda x: -x[1]):
            writer.writerow({"intent": intent, "sessions": count, "pct": round(count / total_sessions * 100, 2)})

    # Transition matrix CSV
    tm = _build_transition_matrix(rows)
    tm_path = data_dir / "transition_matrix.csv"
    with tm_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["from_action", "to_action", "count"])
        writer.writeheader()
        for src in ACTIONS:
            for dst in ACTIONS:
                cnt = tm.get(src, {}).get(dst, 0)
                if cnt > 0:
                    writer.writerow({"from_action": src, "to_action": dst, "count": cnt})

    # Journey samples
    samples = _journey_samples(rows, n=30)
    journey_path = data_dir / "journey_samples.txt"
    journey_path.write_text("\n".join(samples), encoding="utf-8")

    # Invalid transition report
    violations = _validate_constraints(rows)
    invalid_path = data_dir / "invalid_transition_report.json"
    invalid_path.write_text(json.dumps(violations, indent=2, ensure_ascii=False), encoding="utf-8")

    # Dataset profile
    profile = {
        "n_users": len({r["user_id"] for r in rows}),
        "n_sessions": len({r["session_id"] for r in rows}),
        "n_interactions": len(rows),
        "n_products": len({r["product_id"] for r in rows}),
        "n_categories": len({r["category"] for r in rows}),
        "n_behaviors": len(ACTIONS),
        "behaviors": ACTIONS,
        "action_distribution": dist,
        "intent_distribution": intent_dist,
        "constraint_violations": violations,
        "columns": fieldnames,
    }
    profile_path = data_dir / "dataset_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "csv": csv_path, "sample": sample_path, "dist": dist_path,
        "intent_dist": intent_path, "transition": tm_path,
        "journey": journey_path, "invalid": invalid_path, "profile": profile_path,
    }


def run(seed: int = 42) -> dict[str, Path]:
    base_dir = Path(__file__).resolve().parents[1]
    data_dir = base_dir / "data"
    rows = generate(seed=seed, n_users=5000)
    paths = save(rows, data_dir)

    dist = dict(Counter(r["action"] for r in rows))
    total = sum(dist.values())
    n_u = len({r["user_id"] for r in rows}); n_s = len({r["session_id"] for r in rows})
    print(f"Generated {len(rows):,} interactions | {n_u:,} users | {n_s:,} sessions")
    print("\nAction distribution:")
    for action, count in sorted(dist.items(), key=lambda x: -x[1]):
        bar = "#" * int(count / total * 50)
        print(f"  {action:<20} {count:>7,} ({count/total*100:5.1f}%) {bar}")

    violations = json.loads(paths["invalid"].read_text())
    print(f"\nConstraint violations: {violations}")
    print(f"\nJourney samples -> {paths['journey']}")
    return paths


if __name__ == "__main__":
    run()