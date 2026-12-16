"""Hourly quiz scheduler for the house accounts.

The roster lives in the admin-only Firestore doc quiz_bot_config/roster:
  {bots: [{id, tier, hour}], retired: [id], baselineActive: int,
   pendingProfiles: [{id, on: YYYY-MM-DD, fields: {...}}]}
Logs name accounts by roster position only, never by id or name.

Scheduled GitHub runs are often hours late or skipped, so every run
writes all answers that are due, catches up the previous two days of the
same month, and stamps each answer with its planned time, not the run time.

--dry-run previews without writing. --as-of YYYY-MM-DD replays one past day.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

ROSTER = ("quiz_bot_config", "roster")
LEADERBOARD = "quiz_leaderboard"
SLOTS = range(3, 22)  # UTC hours covered by the workflow schedule
MAX_PLAYERS = 12

POINTS = {"easy": 5, "medium": 10, "hard": 20}
ACCURACY_SHIFT = {"easy": 0.12, "medium": 0.0, "hard": -0.20}
# Question ids per difficulty in the app's pool (quiz_questions_data.dart).
QUESTION_IDS = {
    "easy": range(0, 120),
    "medium": range(120, 240),
    "hard": range(240, 360),
}

# tier -> (chance to play on an ordinary day, base accuracy range)
TIERS = {
    "strong": (0.90, (0.80, 0.88)),
    "regular": (0.65, (0.70, 0.80)),
    "casual": (0.40, (0.60, 0.72)),
    "rare": (0.20, (0.55, 0.68)),
}
RETIRE_ORDER = ("rare", "casual", "regular", "strong")
USERS_PER_RETIREMENT = 5
MIN_ACTIVE_BOTS = 5

# Pacing against the best real player ("reference" score below).
CHASE_GAP = 25  # strong accounts push harder when this far behind
SLOW_DOWN = 10  # accounts this far ahead start missing more
CEILING = 20  # never more than this far ahead
DAILY_FLOOR = 4  # reference grows this much per day when real scores are low

# Approximate 1 Ramadan (may be a day off); the month lasts about 30 days.
RAMADAN_STARTS = (
    date(2027, 2, 8),
    date(2028, 1, 28),
    date(2029, 1, 16),
    date(2030, 1, 6),
    date(2030, 12, 26),
)


@dataclass(frozen=True)
class Bot:
    id: str
    tier: str
    hour: int  # preferred UTC hour

    @property
    def attendance(self) -> float:
        return TIERS[self.tier][0]

    @property
    def skill(self) -> float:
        low, high = TIERS[self.tier][1]
        return random.Random(f"skill:{self.id}").uniform(low, high)


@dataclass(frozen=True)
class Leader:
    score: int = 0
    active: bool = False  # answered in the last two days


def in_ramadan(day: date) -> bool:
    return any(start <= day < start + timedelta(days=30) for start in RAMADAN_STARTS)


def month_status(bot: Bot, day: date) -> tuple[int, range]:
    """Day of the month the bot starts playing, and its break days."""
    rng = random.Random(f"month:{bot.id}:{day.year}-{day.month}")
    join = 1
    if bot.tier == "rare" or (bot.tier == "casual" and rng.random() < 0.25):
        join = rng.randint(2, 9)
    pause = range(0)
    if bot.tier in ("regular", "casual") and rng.random() < 0.15:
        start = rng.randint(8, 20)
        pause = range(start, start + rng.randint(4, 8))
    return join, pause


def is_available(bot: Bot, day: date, retired: set[str]) -> bool:
    if bot.id in retired:
        return False
    join, pause = month_status(bot, day)
    return day.day >= join and day.day not in pause


def daily_plan(day: date, bots: list[Bot], retired: set[str] = frozenset()) -> dict[str, int]:
    """Who plays on [day] and at which distinct UTC hour. Stable across runs."""
    rng = random.Random(f"plan:{day}")
    ramadan = in_ramadan(day)
    boost = {4: 0.12, 5: 0.05}.get(day.weekday(), 0.0) + (0.15 if ramadan else 0.0)
    pool = [bot for bot in bots if is_available(bot, day, retired)]
    players = [bot for bot in pool if rng.random() < min(0.97, bot.attendance + boost)]
    spare = sorted((bot for bot in pool if bot not in players), key=lambda b: -b.attendance)
    while len(players) < min(6, len(pool)):
        players.append(spare.pop(0))
    rng.shuffle(players)

    slots = list(SLOTS)
    plan = {}
    for bot in players[:MAX_PLAYERS]:
        usual = bot.hour
        if ramadan and rng.random() < 0.6:
            usual = rng.choice((16, 17, 18, 19, 20))  # after iftar
        elif day.weekday() in (4, 5) and usual < 12:
            usual += 2  # weekend lie-in
        target = rng.gauss(usual, 1.6) if rng.random() < 0.85 else rng.choice(slots)
        if target >= 20 and rng.random() < 0.5:
            target = 18.5  # most people are asleep near midnight in the Gulf
        hour = min(slots, key=lambda slot: (abs(slot - target), slot))
        plan[bot.id] = hour
        slots.remove(hour)
    return dict(sorted(plan.items(), key=lambda item: item[1]))


def answer(bot: Bot, data: dict, day: date, leader: Leader) -> dict | None:
    last = data.get("lastAnsweredDate") or ""
    if last >= day.isoformat():
        return None

    rng = random.Random(f"answer:{day}:{bot.id}")
    score = data.get("totalScore", 0)
    reference = max(leader.score, DAILY_FLOOR * day.day)
    chasing = bot.tier == "strong" and leader.active and leader.score - score > CHASE_GAP
    difficulty = rng.choice(
        ("medium", "hard", "hard") if chasing else ("easy", "medium", "hard")
    )
    accuracy = bot.skill + ACCURACY_SHIFT[difficulty] + (0.15 if chasing else 0.0)
    if score >= reference + SLOW_DOWN:
        accuracy -= 0.3
    correct = rng.random() < accuracy and score + POINTS[difficulty] <= reference + CEILING
    points = POINTS[difficulty] if correct else 0

    answered = json.loads(data.get("answeredIdsJson") or "[]")
    fresh = [q for q in QUESTION_IDS[difficulty] if q not in answered]
    answered.append(rng.choice(fresh or list(QUESTION_IDS[difficulty])))

    consecutive = last == (day - timedelta(days=1)).isoformat()
    previous = data.get("streak", 0) if consecutive else 0
    return {
        "totalScore": score + points,
        "totalAnswered": data.get("totalAnswered", 0) + 1,
        "correctAnswers": data.get("correctAnswers", 0) + int(correct),
        "streak": previous + 1 if correct else 0,
        "lastAnswerCorrect": correct,
        "lastAnswerPoints": points,
        "lastAnsweredDate": day.isoformat(),
        "answeredIdsJson": json.dumps(answered, separators=(",", ":")),
    }


def retirements(bots: list[Bot], retired: list[str], active: int, baseline: int) -> list[str]:
    """Retire one account per five new active players. Never un-retires."""
    wanted = max(0, (active - baseline) // USERS_PER_RETIREMENT)
    wanted = min(wanted, len(bots) - MIN_ACTIVE_BOTS)
    if wanted <= len(retired):
        return retired
    queue = sorted(
        (bot for bot in bots if bot.id not in retired),
        key=lambda bot: RETIRE_ORDER.index(bot.tier),
    )
    return retired + [bot.id for bot in queue[: wanted - len(retired)]]


def run(service_account_path: str, dry_run: bool, as_of: date | None) -> None:
    import firebase_admin
    from firebase_admin import credentials, firestore
    from google.cloud.firestore_v1.base_query import FieldFilter

    now = datetime.now(timezone.utc)
    day = as_of or now.date()
    if day > now.date():
        raise ValueError("Cannot replay a future quiz day")
    live = day == now.date()
    firebase_admin.initialize_app(credentials.Certificate(service_account_path))
    db = firestore.client()

    roster_ref = db.collection(ROSTER[0]).document(ROSTER[1])
    roster = roster_ref.get().to_dict()
    if not roster or not roster.get("bots"):
        raise SystemExit("Roster document is missing; nothing to do.")
    bots = [Bot(b["id"], b["tier"], int(b["hour"])) for b in roster["bots"]]
    ids = {bot.id for bot in bots}
    label = {bot.id: f"#{i + 1:02d}" for i, bot in enumerate(bots)}
    board = db.collection(LEADERBOARD)

    # Real players active in the last week decide how many accounts retire.
    since = (day - timedelta(days=6)).isoformat()
    recent = board.where(filter=FieldFilter("lastAnsweredDate", ">=", since)).stream()
    active = sum(1 for doc in recent if doc.id not in ids)
    retired = list(roster.get("retired", []))
    if live:
        updated = retirements(bots, retired, active, roster.get("baselineActive", active))
        if updated != retired:
            print(f"{active} active players: retiring {[label[i] for i in updated[len(retired):]]}")
            if not dry_run:
                roster_ref.update({"retired": updated})
            retired = updated

    leader = Leader()
    recent_day = (day - timedelta(days=2)).isoformat()
    top = board.order_by("totalScore", direction=firestore.Query.DESCENDING)
    for doc in top.limit(len(ids) + 10).stream():
        if doc.id not in ids:
            data = doc.to_dict()
            leader = Leader(
                data.get("totalScore", 0),
                (data.get("lastAnsweredDate") or "") >= recent_day,
            )
            break

    by_id = {bot.id: bot for bot in bots}
    if live:
        pending = roster.get("pendingProfiles", [])
        due = [p for p in pending if p["on"] <= day.isoformat()]
        for change in due:
            print(f"Profile change for {label[change['id']]} (planned {change['on']})")
            if not dry_run:
                board.document(change["id"]).update(
                    {**change["fields"], "lastUpdated": firestore.SERVER_TIMESTAMP}
                )
        if due and not dry_run:
            roster_ref.update({"pendingProfiles": [p for p in pending if p not in due]})

    for current in catch_up_days(day) if live else [day]:
        plan = daily_plan(current, bots, set(retired))
        print(
            f"{current} UTC: {active} active players, leader {leader}, "
            f"schedule {{{', '.join(f'{label[i]}: {h}' for i, h in plan.items())}}}, "
            f"dry run: {dry_run}"
        )
        for bot_id, hour in plan.items():
            if current == now.date() and hour > now.hour:
                break
            ref = board.document(bot_id)
            snapshot = ref.get()
            if not snapshot.exists:
                print(f"Missing {label[bot_id]}, skipping")
                continue
            update = answer(by_id[bot_id], snapshot.to_dict(), current, leader)
            if update is None:
                continue
            stamp = planned_time(current, hour, bot_id, now)
            shown = {k: v for k, v in update.items() if k != "answeredIdsJson"}
            print(f"{label[bot_id]} at {stamp:%H:%M} UTC: {shown}")
            if not dry_run:
                update["lastAnsweredTimestamp"] = stamp
                update["lastUpdated"] = stamp
                ref.update(update, option=db.write_option(last_update_time=snapshot.update_time))


def catch_up_days(today: date) -> list[date]:
    """Today plus up to two missed days, never crossing the monthly reset."""
    days = [today - timedelta(days=n) for n in (2, 1, 0)]
    return [d for d in days if d.month == today.month]


def planned_time(day: date, hour: int, bot_id: str, now: datetime) -> datetime:
    minute = random.Random(f"minute:{day}:{bot_id}").randint(0, 59)
    return min(datetime(day.year, day.month, day.day, hour, minute, tzinfo=timezone.utc), now)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--service-account", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Preview all due answers")
    parser.add_argument("--as-of", type=date.fromisoformat, help="Replay a past UTC date")
    args = parser.parse_args()
    run(args.service_account, args.dry_run, args.as_of)
