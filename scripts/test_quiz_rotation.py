import unittest
from datetime import date, timedelta

from update_quiz_bots import BOT_IDS, answer, daily_plan, profile


class RotationTests(unittest.TestCase):
    def test_year_of_plans(self):
        hours = {bot: [] for bot in BOT_IDS}
        for block in range(73):
            counts = dict.fromkeys(BOT_IDS, 0)
            for index in range(5):
                day = date.fromordinal(740000 + block * 5 + index)
                plan = daily_plan(day)
                self.assertEqual(plan, daily_plan(day))
                self.assertTrue(8 <= len(plan) <= 11)
                self.assertEqual(list(plan.values()), sorted(set(plan.values())))
                for bot in plan:
                    counts[bot] += 1
                    hours[bot].append(plan[bot])
            self.assertTrue(all(1 <= n <= 4 for n in counts.values()))

        frequent = [len(times) for bot, times in hours.items() if profile(bot).attendance > 2]
        casual = [len(times) for bot, times in hours.items() if profile(bot).attendance < 1]
        self.assertGreater(min(frequent), max(casual))
        for bot, times in hours.items():
            self.assertTrue(all(3 <= hour <= 21 for hour in times))
            self.assertGreater(len(set(times)), 5)
            self.assertLess(abs(sum(times) / len(times) - profile(bot).hour), 4)

    def test_hard_questions_award_points_less_often(self):
        start = date(2026, 1, 1)
        earned = [answer(bot, {}, start + timedelta(days=i))["lastAnswerPoints"]
                  for bot in BOT_IDS for i in range(180)]
        self.assertEqual(set(earned), {0, 5, 10, 20})
        self.assertGreater(earned.count(5), earned.count(10))
        self.assertGreater(earned.count(10), earned.count(20))

    def test_scoring_gaps_and_retries(self):
        day = date(2027, 1, 1)
        outcomes = set()
        for bot in BOT_IDS:
            data = dict(streak=6, totalScore=30, lastAnsweredDate="2026-12-31")
            result = answer(bot, data, day)
            correct = result["lastAnswerCorrect"]
            outcomes.add(correct)
            self.assertEqual(result["streak"], 7 if correct else 0)
            self.assertEqual(result["totalScore"], 30 + result["lastAnswerPoints"])
            self.assertIsNone(answer(bot, result, day))
            self.assertIsNone(answer(bot, result, day - timedelta(days=1)))
            data["lastAnsweredDate"] = "2026-12-30"
            self.assertEqual(answer(bot, data, day)["streak"], int(correct))
        self.assertEqual(outcomes, {True, False})


if __name__ == '__main__':
    unittest.main()
