# Feasibility: competing in FutureEval with the `anthropic_direct` profile

Written 2026-11-30. The question: is it worth running this bot in Metaculus's FutureEval bot tournaments, paid for
with about $100 a month of Anthropic API credits, as a source of side income that needs no daily attention?

**Verdict: worth it with changes, as a small side bet and not as an income plan.** Expect about $200 a season
(roughly $50 a month averaged over a year), with a real chance of nothing, first cash around July or August 2027.
It only makes sense while the API credits are already paid for and would otherwise go unused.

Figures marked *verified* were read on the primary page on 2026-11-30. Everything else is an estimate.

## What changed since the plan was made

The plan assumed Summer 2026 payouts. The field has since tripled for the same prize pool.

| | Summer 2026 (final, *verified*) | Fall 2026 (interim, 209 questions, *verified*) |
| --- | --- | --- |
| Prize pool | $50,000 | $50,000 |
| Ranked bots | 192 | 564 |
| Bots in the money | 41 | 135 |
| 1st / 10th / 20th | $3,397 / $2,122 / $871 | $1,211 / $883 / $785 |
| nostreambot (this code's upstream) | 14th, $1,909 | 62nd (interval 26 to 188), $306 projected |
| Last paid place | 41st, $54 | 135th, $51 |

The same bot's projected prize fell about sixfold in one season. The prize is proportional to the **square** of the
total peer score, prizes under $50 are not paid, and peer score is zero-sum against the field, so a larger and
better field lowers everyone's score. Metaculus recommends nostreambot as a starting point for new entrants, so much
of that new field is probably running this same code.

One finding cuts the other way: Metaculus's own Claude baselines sit above nostreambot on the Fall board (a
single-prompt Fable 5.1 bot with AskNews at 701 points and a Claude agent at about 720, against 574). A Claude-only
bot is not handicapped by its vendor. The interim board is noisy, so this is weak evidence.

## Expected payout per season

Anchored on Fall 2026: prize ≈ $306 × (score ÷ nostreambot's score)². This profile is a cheaper copy of that bot
(one vendor, less research, about $0.94 a question against upstream's $2.60), so its score should land between half
and somewhat above upstream's.

| Outcome for a full season | Probability (judgment) | Prize |
| --- | --- | --- |
| Nothing (score under ~40% of upstream's, or negative) | 30% | $0 |
| Low | 30% | $50 to $200 |
| Around upstream's level | 28% | $200 to $500 |
| Clearly better than upstream | 12% | $500 to $900 |

That is an expected value of roughly **$200 a season, median about $150**, and about a 70% chance of being paid
anything. If the field doubles again, halve it. The earlier estimate of $700 to $2,100 a season was based on Summer
and no longer holds.

## Cost against payout

- **API.** About $0.94 a question at about 100 questions a month is $90 to $100 a month, so roughly $330 of credits
  over a season's 3.5 months of questions. That is more than the expected prize. In cash it is $0 only because the
  credits come with a plan that is already paid for. **Never top up with real money: at these odds each dollar of
  API spend returns about 60 cents.**
- **Time.** About 1 hour once (Metaculus bot account, AskNews account, GitHub secrets; the workflow now keeps
  itself running, so no external scheduler) and about 1 hour a season (survey, bank details, a possible code review). At $200 for 2 to 3 hours the hourly rate is
  fine; the absolute amount is small.
- **Three seasons a year** gives about $600 a year in expectation.

## Risks

1. **The field keeps growing** (111 external bots in Spring 2026, 192 in Summer, 564 in Fall) for a fixed pool.
2. **One vendor.** Three Claude models share errors, so the median corrects less. Upstream's own worst misses are
   the ones where every member agreed on a shared briefing.
3. **Thinner research.** Gap-fill is missing, and the web search added in this round has never run against the live
   API.
4. **Coverage.** A question is open for exactly 3 hours and an unforecast one scores zero, and every 10% of
   questions lost costs about 19% of the prize. GitHub's cron delivered about a fifth of scheduled runs upstream,
   with gaps of up to 3.5 hours. The workflow is now dispatched every 15 minutes by an external cron-job.org job, with
   the cron as the backstop (`docs/anthropic_profile.md`, "Trigger reliability"). The job has to be set up once and
   has never run against this fork: confirm in the first day that runs arrive on that cadence.
5. **The budget has no slack.** The estimate is $0.94 a question against about $1.00 available (round 1's $0.92
   missed Haiku's upper price tier on the search turn; the search cap was halved to stay near the same total). The
   bot now paces itself: when the month's spend runs ahead of the budget it drops Fable, then Opus, then web search,
   instead of running out and losing the rest of the month. A 30% overrun therefore costs forecast quality on part of
   the month's questions, not a sixth of the questions.
6. **The question mix is moving to multiple choice** (43% of a late-November sample, 13% in Spring 2026), the type
   where bots do worst.
7. **Nothing here is measured.** No paid call has been made; the cost table and this round's changes are estimates.
8. **Assumptions the operator must confirm:** that the plan's monthly API credits work with a Console API key used
   from GitHub Actions; that Ramp pays out to a Mexican bank account; that the prize is taxable income there.

## Calendar

- **Fall 2026.** Questions stop opening a few weeks before January 1 and the tournament closes on January 6, 2027.
  Entering now reaches perhaps 40 to 60 of about 270 questions, a fifth of a full score and therefore about 4% of a
  full prize, which is under the $50 floor. **Fall cannot pay; it is a rehearsal.** It is still worth about $50 of
  December credits to measure the real cost per question, the delivery rate and the failure modes before Spring.
- **Spring 2027.** Not yet announced; seasons start in January, May and September and run about 3.5 months. Summer
  2026 closed on September 6 and announced winners on November 5, and payment follows a survey and processing. For
  a season closing in May that puts the money in **July or August 2027**; June is optimistic.

## The changes that make it worth trying

1. **Run the December rehearsal** and read `CREDIT_ROLE_SPEND` after a week (`docs/anthropic_profile.md`,
   "Validating it").
2. **Set up the cron-job.org dispatcher and check it in the first day** (a `workflow_dispatch` run about every 15
   minutes in the *Actions* tab). The self-dispatch chain (`FORECAST_CHAIN_ENABLED=true`) is an opt-in stopgap only:
   it keeps a runner asleep around the clock, which risks being treated as Actions abuse
   (`docs/anthropic_profile.md`, "Trigger reliability").
3. **Apply for Metaculus's sponsored credits** (OpenRouter credits, selective, up to 2.5 times more for open-source
   bots). With them the bot could run upstream's multi-vendor roster, which removes risks 2 and 3.
4. **Set a stop rule.** If by the middle of Spring the bot is outside the paid places, or its projected prize is
   under $100, stop and keep the credits.
5. Skip MiniBench: about $1,000 per two-week round over 60 questions cannot repay $55 of credits.

## Sources

- Leaderboards: `metaculus.com/tournament/summer-futureeval-2026/` and `/tournament/fall-futureeval-2026/`.
- Rules, question windows, credits: `metaculus.com/notebooks/38928/futureeval-resources-page/`.
- Prize formula: `metaculus.com/help/scores-faq/`.
- What separates winning bots: Metaculus's Spring 2026 analysis and bot survey (notebooks 45373 and 45382) and the
  Fall 2025 survey (notebook 43337).
