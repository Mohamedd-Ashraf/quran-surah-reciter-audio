"""Run hourly in UTC. Use --dry-run to preview due answers without writes."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

BOT_IDS = tuple(f"bot_{i:02d}" for i in range(1, 16))


@dataclass(frozen=True)
class Profile:
    hour: int  # Preferred UTC hour on weekdays
    attendance: float
    skill: float


def profile(bot: str) -> Profile:
    # Mix morning, midday and evening routines across attendance levels.
    index = BOT_IDS.index(bot)
    return Profile(
        hour=(4, 6, 11, 14, 19, 8, 16, 18, 20, 12, 5, 10, 15, 17, 21)[index],
        attendance=(2.8, 1.3, 0.6)[index % 3],
        skill=random.Random(f"skill:{bot}").uniform(0.62, 0.82),
    )


def daily_plan(day: date) -> dict[str, int]:
    """Assign distinct UTC hours, stable across independent scheduler runs."""
    block, index = divmod(day.toordinal(), 5)
    roster = list(BOT_IDS)
    random.Random(f"rotation:{block}").shuffle(roster)
    groups = [roster[i:i + 3] for i in range(0, len(roster), 3)]
    # Everyone gets a day off and a guaranteed turn per five-day block.
    regulars = groups[(index + 1) % 5]
    available = [bot for bot in roster if bot not in groups[index] + regulars]
    rng = random.Random(f"plan:{day}")
    weekend = day.weekday() in (4, 5)
    # Weighted sampling without replacement. Casual players return more on weekends.
    players = regulars.copy()
    for _ in range(rng.randint(5, 8)):
        weights = [profile(bot).attendance for bot in available]
        if weekend:
            weights = [weight ** 0.5 for weight in weights]
        chosen = rng.choices(available, weights=weights)[0]
        players.append(chosen)
        available.remove(chosen)

    slots = list(range(3, 22))
    rng.shuffle(players)
    plan = {}
    for bot in players:
        usual = profile(bot).hour
        if weekend and usual < 12:
            usual += 2
        target = rng.gauss(usual, 1.6) if rng.random() < 0.85 else rng.choice(slots)
        hour = min(slots, key=lambda slot: abs(slot - target))
        plan[bot] = hour
        slots.remove(hour)
    return dict(sorted(plan.items(), key=lambda item: item[1]))


def answer(bot: str, data: dict, day: date) -> dict | None:
    last = data.get("lastAnsweredDate") or ""
    if last >= day.isoformat():
        return None

    rng = random.Random(f"answer:{day}:{bot}")
    # The quiz pool has equal numbers of easy, medium and hard questions.
    difficulty = rng.choice((5, 10, 20))
    accuracy = profile(bot).skill + {5: 0.12, 10: 0, 20: -0.20}[difficulty]
    correct = rng.random() < accuracy
    points = difficulty if correct else 0
    consecutive = last == (day - timedelta(days=1)).isoformat()
    previous = data.get("streak", 0) if consecutive else 0
    return {
        "totalScore": data.get("totalScore", 0) + points,
        "totalAnswered": data.get("totalAnswered", 0) + 1,
        "correctAnswers": data.get("correctAnswers", 0) + int(correct),
        "streak": previous + 1 if correct else 0,
        "lastAnswerCorrect": correct,
        "lastAnswerPoints": points,
        "lastAnsweredDate": day.isoformat(),
    }


def run(service_account_path: str, dry_run: bool, as_of: date | None) -> None:
    import firebase_admin
    from firebase_admin import credentials, firestore

    now = datetime.now(timezone.utc)
    day = as_of or now.date()
    if day > now.date():
        raise ValueError("Cannot replay a future quiz day")
    firebase_admin.initialize_app(credentials.Certificate(service_account_path))
    db = firestore.client()
    plan = daily_plan(day)
    print(f"{day} UTC schedule: {plan}, dry run: {dry_run}")
    for bot, hour in plan.items():
        if day == now.date() and hour > now.hour:
            break
        ref = db.collection("quiz_leaderboard").document(bot)
        snapshot = ref.get()
        if not snapshot.exists:
            print(f"Missing {bot}, skipping")
            continue
        update = answer(bot, snapshot.to_dict(), day)
        if update is None:
            continue
        print(f"{bot} at {hour:02}:00 UTC slot: {update}")
        if not dry_run:
            update["lastUpdated"] = firestore.SERVER_TIMESTAMP
            ref.update(update, option=db.write_option(last_update_time=snapshot.update_time))
        # Spread delayed jobs over remaining ticks. Historical replays run in full.
        if day == now.date() and not dry_run:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--service-account", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Preview all due answers")
    parser.add_argument("--as-of", type=date.fromisoformat, help="Replay a past UTC date")
    args = parser.parse_args()
    run(args.service_account, args.dry_run, args.as_of)
