import json
import unittest
from datetime import date, timedelta

from update_quiz_bots import (
    CEILING,
    QUESTION_IDS,
    Bot,
    Leader,
    answer,
    catch_up_days,
    planned_time,
    daily_plan,
    in_ramadan,
    month_status,
    retirements,
)

TIERS = ["strong"] * 2 + ["regular"] * 5 + ["casual"] * 5 + ["rare"] * 3
HOURS = (4, 6, 11, 14, 19, 8, 16, 18, 20, 12, 5, 10, 15, 17, 21)
BOTS = [Bot(f"Uid{i:02d}xYz", tier, HOURS[i]) for i, tier in enumerate(TIERS)]


def days(start, count):
    return [start + timedelta(days=i) for i in range(count)]


def simulate(month_start, leader_per_day):
    """Play one month; the real leader gains [leader_per_day] daily."""
    docs = {bot.id: {} for bot in BOTS}
    leader = 0
    for day in days(month_start, 30):
        leader += leader_per_day
        for bot_id in daily_plan(day, BOTS):
            bot = next(b for b in BOTS if b.id == bot_id)
            update = answer(bot, docs[bot_id], day, Leader(leader, leader_per_day > 0))
            docs[bot_id].update(update)
    return docs, leader


class PlanTests(unittest.TestCase):
    def test_year_of_plans(self):
        counts = {bot.id: 0 for bot in BOTS}
        for day in days(date(2026, 1, 1), 365):
            plan = daily_plan(day, BOTS)
            self.assertEqual(plan, daily_plan(day, BOTS))
            self.assertTrue(6 <= len(plan) <= 12)
            self.assertEqual(list(plan.values()), sorted(set(plan.values())))
            self.assertTrue(all(3 <= hour <= 21 for hour in plan.values()))
            for bot_id in plan:
                counts[bot_id] += 1
        by_tier = {t: [counts[b.id] for b in BOTS if b.tier == t] for t in set(TIERS)}
        self.assertGreater(min(by_tier["strong"]), max(by_tier["regular"]))
        self.assertGreater(min(by_tier["regular"]), max(by_tier["casual"]))
        self.assertGreater(min(by_tier["casual"]), max(by_tier["rare"]))
        self.assertGreater(min(by_tier["rare"]), 20)

    def test_late_joins_and_breaks(self):
        late = paused = 0
        for month in range(1, 13):
            first = date(2026, month, 1)
            for bot in BOTS:
                join, pause = month_status(bot, first)
                late += join > 1
                paused += len(pause) > 0
                for day in days(first, join - 1):
                    self.assertNotIn(bot.id, daily_plan(day, BOTS))
                if bot.tier == "strong":
                    self.assertEqual((join, len(pause)), (1, 0))
        self.assertTrue(3 * 12 <= late <= 6 * 12)
        self.assertTrue(6 <= paused <= 3 * 12)

    def test_fridays_and_ramadan_are_busier(self):
        year = days(date(2026, 1, 1), 365 * 4)
        def mean(sample):
            return sum(len(daily_plan(d, BOTS)) for d in sample) / len(sample)
        fridays = [d for d in year if d.weekday() == 4 and not in_ramadan(d)]
        weekdays = [d for d in year if d.weekday() in (0, 1, 2) and not in_ramadan(d)]
        ramadan = [d for d in year if in_ramadan(d)]
        self.assertGreater(mean(fridays), mean(weekdays) + 0.5)
        self.assertGreater(mean(ramadan), mean(weekdays) + 1)
        evening = [h for d in ramadan for h in daily_plan(d, BOTS).values() if h >= 16]
        normal = [h for d in weekdays for h in daily_plan(d, BOTS).values() if h >= 16]
        ramadan_hours = sum(len(daily_plan(d, BOTS)) for d in ramadan)
        weekday_hours = sum(len(daily_plan(d, BOTS)) for d in weekdays)
        self.assertGreater(len(evening) / ramadan_hours, len(normal) / weekday_hours)

    def test_retired_accounts_stop_and_stay_retired(self):
        self.assertEqual(retirements(BOTS, [], active=12, baseline=8), [])
        first = retirements(BOTS, [], active=13, baseline=8)
        self.assertEqual([b.tier for b in BOTS if b.id in first], ["rare"])
        self.assertEqual(retirements(BOTS, first, active=9, baseline=8), first)
        self.assertEqual(len(retirements(BOTS, [], active=500, baseline=8)), len(BOTS) - 5)
        for day in days(date(2026, 3, 1), 31):
            self.assertTrue(set(first).isdisjoint(daily_plan(day, BOTS, set(first))))


class AnswerTests(unittest.TestCase):
    def test_question_ids_match_points_and_never_repeat(self):
        docs, _ = simulate(date(2026, 4, 1), 7)
        for bot in BOTS:
            ids = json.loads(docs[bot.id].get("answeredIdsJson", "[]"))
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(ids), docs[bot.id].get("totalAnswered", 0))
        update = answer(BOTS[3], {}, date(2026, 4, 2), Leader(500, True))
        question = json.loads(update["answeredIdsJson"])[0]
        level = next(k for k, ids in QUESTION_IDS.items() if question in ids)
        if update["lastAnswerCorrect"]:
            self.assertEqual({"easy": 5, "medium": 10, "hard": 20}[level], update["lastAnswerPoints"])

    def test_pacing_keeps_bots_within_reach(self):
        for month in range(1, 13):
            for pace in (4, 8, 11, 14):
                docs, leader = simulate(date(2027, month, 1), pace)
                scores = sorted((d.get("totalScore", 0) for d in docs.values()), reverse=True)
                self.assertLessEqual(scores[0], leader + CEILING)
                # Someone stays close enough to chase.
                if pace <= 11:  # near-perfect players should pull clear
                    self.assertGreaterEqual(scores[0], leader - 30, (month, pace, scores))
        # Scores spread out instead of bunching together.
        docs, _ = simulate(date(2027, 5, 1), 8)
        scores = sorted(d.get("totalScore", 0) for d in docs.values())
        self.assertGreater(scores[-1] - scores[0], 60)

    def test_scoring_gaps_and_retries(self):
        day = date(2027, 1, 1)
        outcomes = set()
        for bot in BOTS:
            data = dict(streak=6, totalScore=30, lastAnsweredDate="2026-12-31")
            result = answer(bot, data, day, Leader(200, True))
            correct = result["lastAnswerCorrect"]
            outcomes.add(correct)
            self.assertEqual(result["streak"], 7 if correct else 0)
            self.assertEqual(result["totalScore"], 30 + result["lastAnswerPoints"])
            self.assertIsNone(answer(bot, result, day, Leader()))
            data["lastAnsweredDate"] = "2026-12-30"
            self.assertEqual(answer(bot, data, day, Leader(200, True))["streak"], int(correct))
        self.assertEqual(outcomes, {True, False})


class LateRunTests(unittest.TestCase):
    def test_catch_up_stays_inside_the_month(self):
        self.assertEqual(catch_up_days(date(2027, 1, 10)),
                         [date(2027, 1, 8), date(2027, 1, 9), date(2027, 1, 10)])
        self.assertEqual(catch_up_days(date(2027, 1, 2)), [date(2027, 1, 1), date(2027, 1, 2)])
        self.assertEqual(catch_up_days(date(2027, 1, 1)), [date(2027, 1, 1)])

    def test_answers_carry_their_planned_time(self):
        from datetime import datetime, timezone
        late = datetime(2027, 1, 10, 22, 38, tzinfo=timezone.utc)
        stamp = planned_time(date(2027, 1, 10), 7, "abc", late)
        self.assertEqual((stamp.date(), stamp.hour), (date(2027, 1, 10), 7))
        self.assertEqual(stamp, planned_time(date(2027, 1, 10), 7, "abc", late))
        early = datetime(2027, 1, 10, 7, 0, tzinfo=timezone.utc)
        self.assertLessEqual(planned_time(date(2027, 1, 10), 7, "abc", early), early)
        yesterday = planned_time(date(2027, 1, 9), 21, "abc", late)
        self.assertEqual((yesterday.day, yesterday.hour), (9, 21))

    def test_missed_days_replay_in_order(self):
        bot = BOTS[0]
        data = {"lastAnsweredDate": "2027-01-07", "streak": 3, "totalScore": 40}
        for day in catch_up_days(date(2027, 1, 10)):
            update = answer(bot, data, day, Leader(300, True))
            data.update(update)
        self.assertEqual(data["lastAnsweredDate"], "2027-01-10")
        self.assertEqual(data["totalAnswered"], 3)


if __name__ == "__main__":
    unittest.main()
