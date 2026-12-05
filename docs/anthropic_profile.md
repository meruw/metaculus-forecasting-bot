# The `anthropic_direct` profile: the bot on a single Anthropic key

This profile runs the bot in the Metaculus FutureEval tournament using only:

| Variable / secret | Required | Purpose |
| --- | --- | --- |
| `METACULUS_TOKEN` | Yes | Token of the Metaculus bot account (reads questions, publishes forecasts). |
| `PERSONAL_ANT_KEY` | Yes | Anthropic Console API key. Every model bills here. |
| `ASKNEWS_API_KEY`, or `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET` | Yes | AskNews, free for Metaculus bot makers. It is the main news source. Newer accounts get a single API key; older ones a client id + secret pair. The key wins when both are set. |
| `FRED_API_KEY` | No | FRED macroeconomic data. Without it the financial provider uses yfinance alone (no key needed). |

No OpenAI, Google, OpenRouter or Exa key is needed, and the profile does not use them even when they exist.

Whether competing with this profile is worth it is a separate question, answered in
[feasibility_analysis.md](feasibility_analysis.md).

## How to turn it on

Set the environment variable `ROSTER_PROFILE=anthropic_direct` **before** the process starts (the models are built
when the modules are imported). With the variable unset the bot behaves exactly as before (the OpenRouter roster). An
unknown value (for example `anthropic-direct`) stops the process with an error instead of falling back to the default
roster.

At startup in this profile the bot checks that `PERSONAL_ANT_KEY` exists and stops before reading questions or
spending anything when it does not. The log carries a line
`ROSTER_PROFILE: anthropic_direct, forecasters=[model@effort, ...], support roles on [...], web_search=on|off`.

## What it does

### Forecasters (ensemble of 3, the median is published)

| Model | Effort (`effort`) | Role in the spend ledger |
| --- | --- | --- |
| `anthropic/claude-opus-5-5` | high | `forecaster:anthropic` |
| `anthropic/claude-fable-5-2` | low (override: `ANTHROPIC_DIRECT_FABLE_EFFORT`) | `forecaster:anthropic_fable` |
| `anthropic/claude-sonnet-5-5` | high | `forecaster:anthropic_sonnet` |

Calls go straight to the Anthropic API through litellm. The effort is sent as `reasoning_effort`, which litellm
translates into `thinking: {type: "adaptive"}` plus `output_config.effort`. This is verified offline in
`tests/test_anthropic_direct_profile.py`, which captures the request body before it leaves. Neither `temperature` nor
`top_p` is sent (these models reject them).

**Why Fable runs at low.** Fable is the largest single cost of a question (about $0.54 at medium, estimated), and at
the tournament's real volume (about 100 questions a month, see "Estimated cost") the profile has roughly $1 a question
to spend. At medium there was no room for the web search provider below, and running out of credits before the month
ends forfeits every remaining question. Low keeps three distinct models in the ensemble. This trade is unmeasured;
`ANTHROPIC_DIRECT_FABLE_EFFORT=medium` (or `high`) in the workflow env restores the depth once a week of real spend
shows there is room. A value outside `low`, `medium`, `high`, `xhigh`, `max` stops the process.

**The model-map backfill.** litellm sends `output_config.effort` only to models its price map flags as supporting it,
and forecasting-tools sets `litellm.drop_params`, under which an unknown model's effort is dropped silently. The map
bundled with the pinned litellm (1.103.7) has no `claude-fable-5-2` (litellm added it in 1.111.0), so whenever
litellm's remote map fetch at import failed, Fable ran at the API's default effort (costlier, about $0.82 a call) and
its spend was booked at no price. `build_direct_anthropic_llm` now registers the model from its `claude-fable-5-1`
sibling with Fable 5.2's own prices (`constants.ANTHROPIC_DIRECT_MODEL_MAP_BACKFILL`) when the map lacks it. A test
pins both the hazard (a plain call loses the effort) and the fix. The startup `WARNING` containing
`DROPS their configured effort` remains as the backstop for a roster edit that adds another unknown model.

There is no OpenRouter fallback. When a call fails (credits exhausted, a 5xx, a model refusal, a timeout) that
member is dropped like any other failure and the median runs over the survivors. A single survivor still publishes
(`MIN_FORECASTERS_TO_PUBLISH = 1`). When all three fail, the question is not published, and "Attempt memory" below
bounds how often it is tried again.

Two things can change this table for a run, both logged: spend pacing forecasts with fewer members when the month's
spend is ahead of the budget ("Spend pacing"), and with `RAW_NEWS_FORECASTER_ENABLED` the Sonnet member reads the raw
news articles instead of the shared briefing ("Input diversity").

### Support roles

| Role | Model | Effort |
| --- | --- | --- |
| AskNews briefing (`summarizer`, also `researcher`) | `claude-sonnet-5-5` | low |
| Web search (`native_search`) | `claude-haiku-5-5` (override: `ANTHROPIC_SEARCH_MODEL`) | medium |
| Parser and strict-schema parser (`parser`) | `claude-haiku-5-5` | low |
| Cited-page extractor (`page_digest_extractor`) | `claude-haiku-5-5` | low |
| Financial classifier (`financial_classifier`) | `claude-haiku-5-5` | low |
| Prediction markets: query author and ranker | `claude-haiku-5-5` | low |
| Disagreement analyzer (`crux_analyzer`) | `claude-haiku-5-5` | low (unreachable: stacking is off) |
| Stacker and its fallback | `claude-opus-5-5` / `claude-sonnet-5-5` | high (unreachable: stacking is off) |

The information-leak detector (`LEAKAGE_DETECTOR_MODEL`) runs only in backtests, never in tournament mode, and was
left unchanged.

### Research sources

| Source | State | Reason |
| --- | --- | --- |
| AskNews | On | Main source; summarized by Sonnet. One forecaster can read the raw articles instead ("Input diversity"). |
| Anthropic web search (`ANTHROPIC_SEARCH_ENABLED`) | On in the workflow | Claude with Anthropic's server-side `web_search` tool; see below. |
| Financial data (yfinance, optional FRED) | On | yfinance needs no key; the classifier is Haiku. |
| Time-series anchor | On | Deterministic, no LLM. |
| Prediction markets (Polymarket, Kalshi, Manifold, PredictIt) | On | Public keyless APIs; both LLM stages move to Haiku. |
| Reading the cited resolution sources | On | Its free rungs (HTTP, browser, Wayback) plus the Haiku extractor. |
| OpenAI native search (`NATIVE_SEARCH_ENABLED`) | **Forced off** | Needs OpenAI. |
| Gemini search (`GEMINI_SEARCH_ENABLED`) | **Forced off** | Needs Google. |
| Gap-fill v1 and v2 (`GAP_FILL_ENABLED`, `GAP_FILL_V2_ENABLED`) | **Forced off** | Need OpenAI, Google and Exa. |
| Paid reading with Gemini `url_context` | **Forced off** | Needs Google. |
| Stacking (all three types) | **Forced off** | Already off in production; it also uses OpenAI native search. |

"Forced off" means `env_flag_enabled` returns `False` for those variables in this profile even when the environment
says `true` (the list is `constants.ANTHROPIC_DIRECT_FORCED_OFF_FLAGS`).

### Anthropic web search

Web search is the research source this profile was missing most. Upstream's content audit found native search
supplied about 54% unique content against 16% for AskNews, and in Metaculus's bot-maker surveys the breadth of
research sources is the feature that most consistently separates winners (winners averaged 1.75 sources against 1.00
in Fall 2025; web scraping and web search are the two positive research correlates in Spring 2026).

- **What runs.** One Claude call carrying Anthropic's server-side `web_search` tool
  (`research/providers.py`, `anthropic_search_provider`). The search loop runs on Anthropic's side inside that one
  completion, so there is no client loop. It uses the same research prompt as OpenAI native search and fills the same
  `native_search` slot, so the section heading, the raw log, the fast-path shed and the diagnostics are unchanged.
- **Gate.** `ANTHROPIC_SEARCH_ENABLED=true` **and** the profile. The flag is inert on the OpenRouter roster.
- **Model.** Haiku 5.5 at medium effort. A search turn re-reads its accumulated results on every server-side
  iteration, so the bill is almost all input tokens plus the per-search fee, and Haiku's input price is what makes it
  fit. `ANTHROPIC_SEARCH_MODEL=anthropic/claude-sonnet-5-5` upgrades it (see the levers under "Estimated cost").
- **Haiku 5.5 has two price tiers, and the search cap is set by them.** Up to a 100K-token prompt it bills $0.10 /
  $0.50 per million tokens; past that it bills $0.50 / $2.50 on the **whole** request. A search turn's reported input
  is the sum over its server-side iterations. At an assumed 13K tokens of results per search, 3 searches sum to about
  90K tokens and 6 searches to about 300K, so the same turn costs about $0.04 at 3 searches and about $0.21 at 6
  ($0.15 of tokens at the upper tier plus $0.06 of fees). Round 1 of this guide priced 6 searches at $0.10 by missing
  the tier.
- **Search cap.** `max_uses` is 3 (`ANTHROPIC_SEARCH_MAX_USES`), which keeps a typical turn at the edge of the cheap
  tier and caps the fee at $0.03 a question (Anthropic bills $10 per 1,000 searches). The 13K figure is an
  assumption: after the first live runs, read `max_prompt_tokens` on the `native_search` row of `CREDIT_ROLE_SPEND`.
  Under 100,000 means the turn stayed in the cheap tier; raise the cap only with that number in hand.
- **Tool version.** `web_search_20250305` (basic) on Haiku, `web_search_20260209` (dynamic filtering) on Sonnet, Opus
  and Fable. The dynamic tool trims results with code execution before they reach the context, which would also keep
  a turn inside the cheap tier. Anthropic's documentation lists it for Opus, Sonnet and Fable, and lists programmatic
  tool calling (which it builds on) for Haiku 5.5, so it probably works there too. The default stays on the basic
  tool because a wrong guess is a 400 on every question and no paid call has been made;
  `ANTHROPIC_SEARCH_TOOL_VERSION=web_search_20260209` switches it after one live probe confirms it.
- **Rate limits and overload.** A fast 429 or an overloaded API (529) is retried after 2, 15 and 45 seconds
  (`ANTHROPIC_SEARCH_RETRY_BACKOFFS`), a little over the minute Anthropic's rate-limit buckets refill in. The call
  has no OpenRouter key swap behind it, and a new Console organization starts on the lowest rate-limit tier. A slow
  failure is never retried.
- **A paused or search-less turn is not research.** A long search turn can end with `stop_reason: pause_turn`, which
  litellm reports as a normal stop, so the text that arrived (often one sentence of preamble) used to be accepted as
  the web research section. An answer under 200 characters or without a single link now fails the provider instead
  (`ANTHROPIC_SEARCH_MIN_ANSWER_CHARS`): the run goes red and the forecasters proceed on the other sources.
- **Verified offline:** the request body litellm builds (the tool passes through unchanged, no forced `tool_choice`),
  litellm's parsing of a canned web-search response into the text the forecasters read, litellm's price for such a
  turn in both tiers (tokens plus $0.01 a search), litellm's mapping of a 429 and a 529 into errors the retry
  recognizes, and the answer floor. **Not verifiable without a paid call:** that the API accepts the request, how
  many tokens a real search turn reads, and the quality of the summary.
- **Backtests.** A web search on an already resolved question finds the answer. The provider passes the same
  benchmarking warning into the prompt as native search does, and the backtest leakage screen still applies, but a
  backtest cannot measure what this provider is worth. Only live questions can.

### Input diversity

All three members are Claude models reading one research bundle, and upstream's own finding is that its worst misses
come when every member agrees on a shared briefing. This profile cannot fix that with vendor diversity, so it varies
the input instead.

- **What runs.** With `RAW_NEWS_FORECASTER_ENABLED=true` (on in the workflow, inert outside the profile) the Sonnet
  member's bundle carries the raw AskNews articles in place of the summarizer's briefing, under a banner that hands
  it the screening the briefing would have done (date every fact, check each article against the resolution
  criteria, apply the window rule). Everything else in its bundle is the same, the other members read the shared
  bundle, and the published comment carries the shared bundle. The log line is
  `RAW_NEWS_FORECASTER: question=... model=... shared_chars=... raw_view_chars=...`.
- **Why Sonnet.** The raw articles are several times the briefing's tokens, and Sonnet's input is the cheapest on the
  roster. Estimated extra cost: 16 articles are roughly 5K to 25K tokens against a briefing of about 3K, so +2K to
  +22K input tokens at $2 per million, **+$0.01 to +$0.05 a question**. Read the real figure off `prompt_tokens` on
  the `forecaster:anthropic_sonnet` row.
- **When it does not apply.** In backtests (the research cache holds one bundle per question), after a summarizer
  soft-fail (everyone already reads the raw articles), and when one forecaster runs alone (spend pacing's last two
  levels: there is no ensemble to diversify).
- **Unmeasured, and the one change here whose sign is uncertain.** Upstream credits the briefing's relevance gate and
  its `[PRE-WINDOW]` labels with saving several questions, and the raw view gives both up for one member. A median of
  three bounds what one member can do in either direction. `RAW_NEWS_FORECASTER_ENABLED: 'false'` in the workflow
  restores one shared bundle.

### Likely impact on quality

- **Research is thinner than upstream's, less so than before.** Web search is back through the provider above;
  gap-fill (about 59% unique content upstream) and Gemini search are still missing.
- **Less ensemble diversity.** Upstream combines OpenAI, Anthropic and Google models; here all three are Anthropic
    models, so their errors are more correlated and the median corrects less. Upstream's own finding is that its worst
  misses come when every member agrees on a shared briefing, which this profile cannot mitigate with vendor diversity;
  "Input diversity" above is the partial substitute.
- **Fable at low effort** reasons less than upstream's Fable at medium.
- Stacking was already off in production, so that does not change.

## Per-run cap and spend control

- `MAX_QUESTIONS_PER_RUN`: the maximum number of new questions per run, soonest to close first. Unset keeps the
  bot's default (10). `unlimited` lifts the cap. Any other value that is not a positive integer stops the process.
  Questions left out are logged with `QUESTION_CAP_FORFEIT` and picked up by the next run if they are still open. This
  profile's workflow uses `6`: Metaculus says 5 or fewer questions are usually open at once.
- The Anthropic Console organization will hold promotional credits only and no card, so the API stops answering when
  they run out: there can be no overage charge. A monthly spend limit can also be set in the Console where the account
  offers one.
- **Spend per role is in the logs in dollars** (`CREDIT_ROLE_SPEND`, key `direct`). The Anthropic API reports tokens,
  never dollars, so in this profile the ledger books litellm's price-map estimate for each call, web search fees and
  Haiku's upper price tier included. Before round 1, every row of the profile's ledger read `usd=n/a`. It is an
  estimate from list prices, not an invoice; the Console's usage page is the authority.

### Spend pacing

Credits that run out on the 20th forfeit every question until they renew, and an unforecast question scores zero.
Nobody watches the spend, so the bot paces itself (`metaculus_bot/spend_pacing.py`).

- **The budget.** `MONTHLY_BUDGET_USD` (the workflow sets `95`, overridable with a repository variable of the same
  name). Unset leaves pacing off. `BUDGET_CYCLE_START_DAY` is the day of the month the credits renew, 1 to 28, the
  1st when unset; cycles are in UTC. A malformed value stops the run instead of silently switching pacing off.
- **How it knows the month's spend.** At the end of every run it adds the run's `CREDIT_ROLE_SPEND` total to a ledger
  file (`SPEND_LEDGER_PATH`, `bot_state/ledger.json`) and logs
  `SPEND_LEDGER: cycle_start=... run_usd=... spent_usd=... questions=... runs=...`. A hosted runner keeps nothing
  between runs, so the workflow carries the file ("Bot state between runs" under "GitHub Actions"). The Anthropic
  API offers no way for a plain API key to read its own spend, and the Admin API that can needs a second, more
  powerful key, so the bot counts for itself.
- **The decision.** `headroom` is the remaining budget divided by what the rest of the cycle costs at the budgeted
  daily rate: 1.0 is exactly on pace. The run takes the first level whose minimum it meets:

  | Level | Minimum headroom | Roster | Web search | Estimated cost a question |
  | --- | --- | --- | --- | --- |
  | 0 `full` | 1.00 | Opus, Fable, Sonnet | on | ~$0.94 |
  | 1 `no_fable` | 0.65 | Opus, Sonnet | on | ~$0.60 |
  | 2 `sonnet_only` | 0.40 | Sonnet | on | ~$0.32 |
  | 3 `sonnet_only_no_search` | any | Sonnet | off | ~$0.23 |

  Each minimum is that level's own cost relative to the full roster, rounded up, so a level is only chosen when the
  remaining budget can carry it to the end of the cycle. The members go in order of cost. Two floors keep the edges
  sane: the first tenth of a cycle reads as already elapsed, so one early burst of questions does not throttle the
  roster before there is a rate to judge, and the remaining budget is never spread over less than one day, so the
  last hour of a cycle cannot read a few leftover dollars as unlimited.
- **It is a pure function** of the budget, the spend so far and the date, and every run logs it:
  `SPEND_PACING: level=1 name=no_fable headroom=0.737 spent_usd=60.0000 budget_usd=95.00 cycle_start=2026-11-01
  cycle_end=2026-12-01 ledger=ok forecasters=claude-opus-5-5,claude-sonnet-5-5 web_search=on`. A reduced level logs at
  WARNING. `ledger=missing` or `ledger=unreadable` means it was decided on a spend of zero.
- **It degrades the roster and never skips a question.** The credit limit itself is the hard stop. When the ledger
  says the budget is gone the bot still forecasts at the last level: if the ledger over-counted, the forecast
  publishes, and if not, the calls fail without cost and "Attempt memory" below bounds the retries.
- **What a simulated month shows** (`tests/test_spend_pacing.py`): at the estimated cost and 90 questions the roster
  stays full all month; with real costs 30% to 150% over the estimate, or with twice the questions, the month ends
  within one run's spend of the budget instead of running out between the 12th and the 25th.
- **Why 95 and not 100.** The ledger counts the calls that completed, at list prices. A call that timed out on the
  client side may still be billed, and a run killed by its timeout records nothing. Compare `spent_usd` with the
  Console's usage page after the first week and move the budget by the difference.

### Attempt memory and the account preflight

- **Attempt memory.** The skip guard only knows questions the bot has published on. A question on which every
  forecaster fails (a refusal on all three, say) publishes nothing, so it read as never forecast and every run of its
  3-hour window researched it again, at about $0.20 to $0.30 of research each time. With `QUESTION_ATTEMPTS_PATH`
  (`bot_state/attempts.json`) the bot counts the attempts it starts per question, before any spend, and stops at
  `QUESTION_MAX_ATTEMPTS` (3 when unset), at least 40 minutes apart. The spacing puts the three attempts at roughly 0,
  45 and 90 minutes of the window, so a later one can outlast an outage that an immediate retry would only repeat.
  A skipped question logs `QUESTION_ATTEMPT_SKIP: question=... post_id=... platform=... attempts=... cap=...
  reason=cap|too_soon`; `reason=cap` is a forfeit and logs at WARNING. Off in `test_questions` mode, which re-forecasts
  on purpose.
- **Account preflight.** When a run has questions to forecast, and before it starts any of them, it makes one
  minimal call on Haiku (64 output tokens, a fraction of a cent). A 401, a 403, or a 400 that names the credit
  balance, billing or a usage limit stops the run there with `ANTHROPIC_ACCOUNT_BLOCKED`, red, before any AskNews
  quota is spent on forecasts that cannot be made, and without using an attempt. Any other answer (a 429, a 5xx, a
  timeout) lets the run proceed. A run that finds no new question makes no call at all.

## Estimated cost

Prices per million tokens (input / output): Opus 5.5 $4 / $20, Fable 5.2 $8 / $40, Sonnet 5.5 $2 / $10,
Haiku 5.5 $0.10 / $0.50 up to a 100K-token prompt and $0.50 / $2.50 on the whole request beyond it. Output includes
reasoning (thinking), which bills like text. Web search is $10 per 1,000 searches plus the tokens of the results it
reads.

Assumptions, taken from the repository itself: the forecaster prompt is about 17,000 tokens with full research
(`docs/operations.md`). Output has no direct measurement in this profile; the estimates come from costs measured
upstream (members at about $0.25 per question with Opus at high effort, and one Fable 5.2 call at high effort
measured at $0.82). The search row assumes 3 searches at about 13K tokens of results each, which accumulate to about
90K to 110K input tokens across the server-side iterations, on either side of Haiku's tier boundary.

| Call | Input | Estimated output | Cost |
| --- | --- | --- | --- |
| Opus 5.5, high | 17k × $4/M = $0.068 | ~9k × $20/M = $0.18 | ~$0.25 |
| Fable 5.2, low | 17k × $8/M = $0.136 | ~5k × $40/M = $0.20 | ~$0.34 |
| Sonnet 5.5, high | 17k × $2/M = $0.034 | ~10k × $10/M = $0.10 | ~$0.13 |
| Raw news for Sonnet (input diversity) | +2k to +22k × $2/M | none | ~$0.03 ($0.01 to $0.05) |
| AskNews briefing (Sonnet, low) | ~30k × $2/M = $0.06 | ~3k × $10/M = $0.03 | ~$0.09 |
| Web search (Haiku, medium, 3 searches) | ~90k × $0.10/M = $0.009, or ~110k × $0.50/M = $0.055 | ~2k | $0.04 to $0.09 with the $0.03 fee |
| Market ranker (Haiku) | ~26k × $0.10/M | ~0.7k × $0.50/M | ~$0.003 |
| Page extractor (Haiku, up to 5) | ~40k × $0.10/M | ~2.5k × $0.50/M | ~$0.005 |
| Classifier, query author, parser, account preflight | a few thousand | hundreds | < $0.002 |
| **Total per question** | | | **~$0.94** (search at $0.09) |

- **Plausible range:** from about $0.70 to about $1.40 (longer reasoning on all three members, and a search turn
  that reads more than assumed).
- **Volume.** Fall 2026 opened 209 questions between September 28 and November 29, about 3.3 a day, so plan for
  **about 100 questions a month**, not 90. At ~$0.94 that is ~$94 a month against $100 of credits. It fits with no
  margin, which is why spend pacing is on: when the real cost or the real volume runs over, the bot gives up roster
  members instead of the last third of the month.

### Levers once a week of `CREDIT_ROLE_SPEND` says what a question really costs

Pacing holds the month inside the budget on its own. These are for choosing where the money goes; all are workflow
env edits, no code change.

| Situation | Lever | Estimated effect |
| --- | --- | --- |
| `SPEND_PACING` sits at level 1 or below most of the month | `RAW_NEWS_FORECASTER_ENABLED=false` | about −$0.03 |
| Still reduced | `ANTHROPIC_SEARCH_MAX_USES=2` | about −$0.03, and the turn stays well inside Haiku's cheap tier |
| Still reduced | `ANTHROPIC_SEARCH_ENABLED=false` | about −$0.04 to −$0.09, and the research gap reopens |
| `SPEND_PACING` is always level 0 and `spent_usd` ends the month well under the budget | `ANTHROPIC_DIRECT_FABLE_EFFORT=medium` | about +$0.20, deeper Fable |
| Still under | `ANTHROPIC_SEARCH_MAX_USES=6` | about +$0.12 to +$0.17: the turn crosses the 100K tier |
| Still under | `ANTHROPIC_SEARCH_MODEL=anthropic/claude-sonnet-5-5` | about +$0.15 at 3 searches (~$0.23 a turn), about +$0.45 at 6 (~$0.66) |

Lowering `MAX_QUESTIONS_PER_RUN` does not reduce the cost per question; it only limits how many run per execution.

## GitHub Actions

- Workflow: `.github/workflows/run_bot_on_tournament_anthropic.yaml` ("Forecast on new AI tournament questions
  (Anthropic only)"). It sets `ROSTER_PROFILE=anthropic_direct`, the research flags from the table above,
  `ANTHROPIC_SEARCH_ENABLED=true`, `RAW_NEWS_FORECASTER_ENABLED=true`, `MAX_QUESTIONS_PER_RUN=6`,
  `MONTHLY_BUDGET_USD` (95), the two `bot_state/` paths and `DONATED_OPENROUTER_KEY_ENABLED=false`. It reads the
  secrets `METACULUS_TOKEN`, `PERSONAL_ANT_KEY`, `ASKNEWS_API_KEY` (or `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`) and, optionally,
  `FRED_API_KEY`. Its primary trigger is an external cron-job.org job that dispatches it at :02, :17, :32 and :47
  UTC; a GitHub cron at :07, :22, :37 and :52 is the backstop ("Trigger reliability" below, which has the setup
  steps). It can also be started by hand (`workflow_dispatch`).
- The `schedule:` blocks of `run_bot_on_tournament.yaml`, `run_bot_on_metaculus_cup.yaml`,
  `run_bot_on_minibench.yaml` and `run_bot_on_mantic.yaml` are commented out, so in a fork only this profile's workflow
  runs. They can still be started by hand, but would fail without the OpenRouter keys. `claude.yml` and
  `forecast_notification_test.yaml` have no `schedule:` (the first only reacts to `@claude` comments and uses another
  secret; the second is manual), so they were not touched.
- Steps in the fork: create the secrets under *Settings → Secrets and variables → Actions*, enable Actions in the
  fork (GitHub disables them by default in forks), enable this one workflow under the *Actions* tab (scheduled
  workflows in a fork start disabled) and check that the Metaculus bot account is registered in the tournament.
  Nothing has to be changed under *Settings → Actions → General*: the workflow declares the token permissions it
  needs itself.
- **Token permissions.** Read-only by default. The bot job adds `actions: read` (to fetch the fallback copy of the
  bot state), and only the opt-in chain job adds `actions: write` (to start the next run). No job can write to the
  repository's contents, and the chain job holds no secret. The cron-job.org job uses its own fine-grained token,
  stored at cron-job.org, not in the repository.

### Trigger reliability

Coverage is worth as much as forecast quality. A tournament question is open for exactly 3 hours (41 Fall 2026
questions sampled, no exception), an unforecast question scores zero, and the prize grows with the square of the
total score, so every 10% of questions lost costs about 19% of the prize. Upstream measured that GitHub delivered
about a fifth of this repository's scheduled runs, with gaps of up to 3.5 hours, longer than a whole question window.
`workflow_dispatch` events are not dropped that way, so the workflow has three triggers:

| Trigger | When | Default |
| --- | --- | --- |
| **cron-job.org (primary)** | One external job calls GitHub's workflow-dispatch API at :02, :17, :32 and :47 UTC | Set up once by the operator (below) |
| **GitHub cron (backstop)** | :07, :22, :37 and :52, five minutes after each dispatch | Always on |
| **Self-dispatch chain (fallback)** | The `keep_coverage` job starts the next run 15 minutes after the last one started | **Off**; on only with `FORECAST_CHAIN_ENABLED=true` |

- **How the primary works.** `scripts/cronjob_dispatch_setup.py --profile anthropic_direct` creates one cron-job.org
  job, `metaculus-bot dispatch: anthropic_direct tournament`, that POSTs `{"ref":"main"}` to
  `https://api.github.com/repos/<owner>/<name>/actions/workflows/run_bot_on_tournament_anthropic.yaml/dispatches`
  with a fine-grained GitHub token in its `Authorization` header. It creates none of upstream's jobs. The script is
  idempotent: it matches the job by its exact title, creates it when missing, patches it when any field differs (a
  rotated token included) and otherwise reports `unchanged`. The dry run is the default and writes nothing; neither
  secret is ever printed (the dry run shows `<GH_DISPATCH_TOKEN>` in the token's place).
- **Why the cron stays.** If cron-job.org is down or the token has expired, the cron still delivers about a fifth of
  its firings. A delivered cron firing that lands while a dispatched run is still going queues behind it.
- **Coinciding triggers.** Every trigger shares one concurrency group (`group: ${{ github.workflow }}`,
  `cancel-in-progress: false`): one run at a time, at most one waiting. When a dispatch and a cron firing coincide,
  the second run waits for the first instead of running alongside it, then finds every question already forecast
  and makes no LLM call. No trigger cancels a running run. GitHub only discards a waiting run when a newer trigger
  queues behind it, and the newer one does the same work.
- **Cost.** A run that finds no new question makes no LLM call and takes a few runner-minutes, and nothing sleeps on
  a runner between runs. `--apply` creates a live schedule whose firings can publish forecasts and spend API
  credits, so it is an ask-first step.
- **The free tier's 30-second limit.** A free cron-job.org account stops waiting for GitHub's answer after 30
  seconds and mails a failure. Upstream has run on the free tier since 2026-09 and those mails matched dispatches
  that arrived anyway (GitHub acknowledged slowly; `docs/operations.md` "Scheduling reliability", backlog task-25).
  Before acting on such a mail, check the *Actions* tab for a `workflow_dispatch` run at that minute.

#### Setting up cron-job.org (operator, once)

1. **cron-job.org account and API key.** Sign up at <https://console.cron-job.org/signup> (free) and confirm the
   email. In the console open *Settings*, find the *API* section and create an API key. Copy it; it is shown once.
   The key can be restricted to your own IP address there, since only the setup script uses it.
2. **Fine-grained GitHub token.** On GitHub: *Settings → Developer settings → Personal access tokens → Fine-grained
   tokens → Generate new token*. Resource owner: the account that owns the fork. Expiration: the longest you are
   willing to (at most a year; note the date). *Repository access → Only select repositories* → this fork only.
   *Repository permissions → Actions → Read and write* (GitHub adds *Metadata: Read-only* by itself). Nothing else.
   Generate and copy it (`github_pat_...`).
3. **Put both in `.env`** at the repository root (ignored by git, never committed):

   ```
   CRONJOB_API_KEY=...
   GH_DISPATCH_TOKEN=github_pat_...
   ```

   Optional: `GH_DISPATCH_REPO=<owner>/<name>` replaces `--repo`, and `ROSTER_PROFILE=anthropic_direct` (already
   there if the `.env` runs this profile) replaces `--profile anthropic_direct`. Flags win over the `.env`.
4. **Make sure the workflow is on the fork's default branch** (`main`). GitHub answers 404 to a dispatch for a
   workflow file the default branch does not have, and the job sends `"ref":"main"`. Use `--ref <branch>` only to
   dispatch runs of another branch.
5. **Dry run** (writes nothing; with both secrets set it reads the account to show the plan):

   ```bash
   make cronjob_dispatch_setup ARGS="--profile anthropic_direct --repo <owner>/<name>"
   # or: uv run python scripts/cronjob_dispatch_setup.py --profile anthropic_direct --repo <owner>/<name>
   ```

   Check that it prints `Target: <owner>/<name> ref=main profile=anthropic_direct`, one payload whose `url` points at
   your fork and whose `minutes` are `[2, 17, 32, 47]`, and (with both secrets set) one plan line starting
   `would-create` with `minutes=2,17,32,47 enabled=true` and the title `metaculus-bot dispatch: anthropic_direct
   tournament`. Without the secrets it says it skipped reading the account.
6. **Apply** (creates the live job; from here on every firing is a bot run):

   ```bash
   make cronjob_dispatch_setup ARGS="--profile anthropic_direct --repo <owner>/<name> --apply"
   ```

   It prints `create  id=<job id> ...`. Running it again prints `unchanged`.
7. **Check after an hour.** The *Actions* tab shows runs with `event: workflow_dispatch` at about :02, :17, :32 and
   :47 UTC, and the job's history in the cron-job.org console shows 2xx answers. `make supply_probe` lists the
   questions the bot forfeited.
8. **When the token expires or is revoked**, cron-job.org mails a failure on every firing and only the cron backstop
   is left. Generate a new token (step 2), replace `GH_DISPATCH_TOKEN` in `.env` and run step 6 again: the script
   sees the changed header and patches the job.

#### The fallback: the self-dispatch chain (off by default)

For a fork that cannot use cron-job.org, the workflow keeps an opt-in chain: set the repository variable
`FORECAST_CHAIN_ENABLED=true` (*Settings → Secrets and variables → Actions → Variables*). Any other value, or no
variable, leaves the `keep_coverage` job skipped, and `scripts/forecast_chain.py` refuses on its own as well.

- **The risk.** The waiting job holds a standard runner for most of every interval, about 43,000 runner-minutes a
  month, almost around the clock. That is free on a public repository, but a runner kept asleep to work around the
  scheduler is the kind of usage GitHub may treat as Actions abuse (and can act on against the account). On a
  private repository it would also use up a free plan's 2,000 minutes in under two days. Prefer cron-job.org; use
  the chain only as a stopgap and turn it off again.
- **How it works when on.** The last job, `keep_coverage`, waits until 15 minutes after the bot job started
  (`FORECAST_CHAIN_INTERVAL_MINUTES`, clamped to 5 to 30) and then starts the same workflow through the
  `workflow_dispatch` API with the run's own `GITHUB_TOKEN`. It runs even when the bot job failed. It is the only
  job with `actions: write`. A link that sees another run already queued stops without dispatching, and it
  continues only from the default branch. Its log lines start with `FORECAST_CHAIN:`.
- **How to stop it.** Delete the variable or set it to anything but `true`, or disable the workflow under the
  *Actions* tab. Cancelling a run while its `keep_coverage` job waits also stops the chain until the next trigger.
- **The 60-day rule.** GitHub disables scheduled workflows after 60 days without repository activity. With the chain
  on, a live link re-enables a workflow disabled for inactivity (never one disabled by hand). Without it, re-enable
  the workflow under the *Actions* tab; pushing any commit resets the 60 days. Dispatches from cron-job.org to a
  disabled workflow fail, so the failure mails are the signal.

### Bot state between runs

The spend ledger and the attempt memory are two small JSON files in `bot_state/`. A hosted runner keeps nothing
between runs, so the bot job carries them:

- **Primary copy: the Actions cache.** Every run restores the newest `bot-state-*` entry, and a run that changed
  either file saves a new entry under a unique key (an entry cannot be overwritten). The bot leaves both files
  untouched when it spent nothing and started nothing, so idle polls add no entries. GitHub evicts cache entries
  unread for 7 days, which a run every 15 minutes never allows.
- **Fallback copy: an artifact.** The same run uploads the files as the `bot-state` artifact (60 days), and a run
  whose cache restore found nothing fetches the newest one. On a public repository anyone signed in to GitHub can
  download it: it holds dollar totals and question ids, nothing secret.
- **Stale copies cannot lower a value.** A cycle's spend and a question's attempt count only ever grow, so when two
  copies are present the bot keeps the larger value per cycle and per question (`metaculus_bot/state_files.py`). A
  cache outage therefore costs nothing as long as either copy is reachable.
- **Nothing here can stop a forecast.** Every state step may fail. Without the files the bot reads zero spend and
  zero attempts, logs `ledger=missing`, and forecasts with the full roster as it did before they existed. If both
  copies are lost in the same run mid-month, the month's total restarts from that run; the `SPEND_LEDGER` lines in
  the run logs let the operator see it, and the Console's usage page remains the authority.

## Market Pulse pass

Metaculus's quarterly Market Pulse Challenge pays bot accounts (one entry per person, as a bot or a
human, so the operator's own account must not also enter). The anthropic workflow runs it as a
second step after the tournament step, `python main.py --mode market_pulse`, off until the
repository variable `MARKET_PULSE_ENABLED` is `true`.

- **What it forecasts.** The tournament is `MARKET_PULSE_ID` (constants.py; re-point it each
  quarter, `market-pulse-27q1` next). Its numeric question groups unpack into subquestions that
  open about a week before they close and are scored only on the forecast standing at close, so
  the mode forecasts each subquestion once, inside its last `MARKET_PULSE_FORECAST_WINDOW_HOURS`
  (4), so in practice about four hours before close, when the market data the research reads is
  freshest. Later firings inside the window are retries, bounded by the attempt memory; the
  `CLOSING_SOON` marker logs what each run found. Market Pulse sets `spot_scoring_time` equal to the
  close (API-verified 2026-12-05), which is what makes close the right anchor.
- **Same bot.** The step reuses the tournament step's env block (a YAML anchor), so it shares the
  roster, the spend ledger and the attempt memory; pacing therefore counts both. It writes its own
  status file and log, and its failure fails the job.
- **Cost.** At the measured ~$0.49 a question, 26Q4's 65 subquestions would be about $32 a
  quarter; a late start covers only what is left.

## Validating it (once there are credentials)

Before spending anything, the free check (no network, no keys):

```bash
uv sync --dev
uv run pytest tests/test_anthropic_direct_profile.py tests/test_anthropic_search_provider.py \
  tests/test_spend_pacing.py tests/test_attempt_memory.py tests/test_account_preflight.py \
  tests/test_raw_news_forecaster.py tests/test_forecast_chain.py tests/test_workflow_reliability.py \
  tests/test_cronjob_dispatch_setup.py
```

Use Python 3.12, as the workflow does. On Python 3.14 the tests that go through `asyncio.wait_for` fail inside
forecasting-tools' `nest_asyncio` patch ("Timeout should be used inside a task"), on the untouched upstream code as
well. On Windows, a very long repository path makes some tests and native extensions fail on the 260-character limit;
clone into a short path (for example `C:\src\nsb`).

**Step 1: one question, about $1.** It **publishes** a forecast and a comment on that Metaculus question, so use a
test question (for example from Metaculus's bot testing area) and never an open tournament question.

1. Create a `.env` file at the repository root (it is in `.gitignore`, so it is never committed) with:

   ```
   ROSTER_PROFILE=anthropic_direct
   METACULUS_TOKEN=...
   PERSONAL_ANT_KEY=...
   ASKNEWS_API_KEY=...        # or ASKNEWS_CLIENT_ID + ASKNEWS_SECRET on older accounts
   ANTHROPIC_SEARCH_ENABLED=true
   FINANCIAL_DATA_ENABLED=true
   PREDICTION_MARKETS_ENABLED=true
   RESOLUTION_SOURCE_ENABLED=true
   TS_ANCHOR_ENABLED=true
   DONATED_OPENROUTER_KEY_ENABLED=false
   TEST_QUESTIONS_OVERRIDE=https://www.metaculus.com/questions/<id>/<slug>/
   ```

   Without `TEST_QUESTIONS_OVERRIDE`, the `test_questions` mode forecasts the four example questions in the code
   (about $4).

2. Run:

   ```bash
   uv run python main.py --mode test_questions
   ```

3. Check in the log:
   - the `ROSTER_PROFILE: anthropic_direct` line shows `claude-fable-5-2@low` and `web_search=on`;
   - the provider list (`Using research providers: [...]`) includes `native_search` and not `gemini_search`, and
     there is no `RESEARCH_PROVIDER_FAILED: ... provider=native_search` line. A 400 there most likely means the tool
     version or the model does not match (see "Anthropic web search");
      - the `CREDIT_ROLE_SPEND` lines carry dollars. Compare each role with the table in "Estimated cost"; the
     `forecaster:anthropic_fable` and `native_search` rows are the two estimates this profile most needs measured.
     On the `native_search` row, `max_prompt_tokens` under 100,000 means the search turn stayed in Haiku's cheap
     tier;
   - with `MONTHLY_BUDGET_USD` and `SPEND_LEDGER_PATH=bot_state/ledger.json` in the `.env`, a `SPEND_PACING: level=0`
     line at the start and a `SPEND_LEDGER:` line at the end whose `run_usd` equals the `charged_usd` of
     `CREDIT_RUN_SUMMARY`;
   - the comment published on the question.

**Step 2: the first live week.** Set up the cron-job.org dispatcher ("Setting up cron-job.org" above: dry run, then
`--apply`), start the GitHub workflow by hand once, then let it run. After a day, check the *Actions* tab for a
`workflow_dispatch` run about every 15 minutes, at :02, :17, :32 and :47 UTC. After a week, read the last `SPEND_LEDGER`
line against the Console's usage page, look at which `SPEND_PACING` levels the runs took, apply the levers above, and
run `make supply_probe` to count forfeits. Metaculus's rules forbid previewing the bot's forecasts on open tournament
questions and then changing the bot, so this week measures cost and delivery only; forecasting changes are judged on
resolved questions.

**Step 3: a paired backtest of the roster (built, not run).** Under the profile, `backtest.py` scores one arm per
roster member at its roster effort plus Fable one level up, all on the same cached research, and screens that
research for leakage with Sonnet on the Anthropic API, so the run needs no OpenRouter key
(`metaculus_bot/benchmark/bot_factory.py`, `anthropic_direct_model_specs`). The arms are named
`claude-opus-5-5@high`, `claude-fable-5-2@low`, `claude-sonnet-5-5@high` and `claude-fable-5-2@medium`. It never
publishes. It is a paid command; nobody has run it.

```bash
ROSTER_PROFILE=anthropic_direct ANTHROPIC_SEARCH_ENABLED=false \
  uv run python backtest.py --num-questions 60 --tournament fall-futureeval-2026 --resolved-after 2026-10-01
```

- It needs `METACULUS_TOKEN`, `PERSONAL_ANT_KEY` and AskNews credentials (`ASKNEWS_API_KEY`, or `ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`) in the environment.
- `--include-models fable` runs only the two Fable arms (about $0.90 a question); `--num-questions 4` is the smoke
  test (about $5).
- Estimated cost: research and the leakage screen once per question (~$0.03; AskNews is free) plus four forecaster
  arms (~$0.25 + $0.34 + $0.13 + $0.54), about $1.30 a question, so **roughly $78 for 60 questions**. That is most
  of a month's credits: run it between seasons, or in a month with few questions, and not alongside the live bot.
- The backtest's research is the raw AskNews articles alone (no briefing, no web search, no markets), so it compares
  forecasters on equal input; it does not measure the research changes or input diversity.
- At 60 questions it can only detect differences of several peer points per question; upstream needed 88 questions
  to call its stacker a null. Use questions that resolved after the models' training cutoffs, or the arms are being
  scored on what they remember.

## Known risks

- **Web search is untested against the live API.** See "Anthropic web search" for what is and is not verified. A
  failure costs nothing but the search: the provider is marked errored (which reddens the run) and the forecasters
  proceed on the other sources. A turn that ends on `stop_reason: pause_turn` or never searched is rejected by the
  answer floor instead of being passed on. Live runs on 2026-12-01..04 showed the opposite failure too: 5 of 16
  searched turns returned a full 2.7k-4.2k character answer with no citation metadata, and the floor discarded it.
  An answer of at least `ANTHROPIC_SEARCH_MIN_UNCITED_ANSWER_CHARS` (1000) with no citations now carries the list of
  results the turn read, under `ANTHROPIC_SEARCH_UNCITED_SOURCES_HEADER`, so it is kept and logged as
  `ANTHROPIC_SEARCH_UNCITED`; a shorter (paused) or search-less turn still fails.
- **The fork's dispatcher and the bot-state steps have never run.** The setup script is tested against a fake
  cron-job.org API and upstream has used the same job shape since 2026-09, but no job points at this fork yet. Also
  untested on GitHub's side: that `actions/cache@v5` restores by prefix as documented, and that the artifact listing
  returns the newest `bot-state`. Every one of these fails soft (the cron still fires; the bot reads zero spend).
  Check them in the first day ("Validating it").
- **The spend ledger is an estimate that reads low.** It counts completed calls at list prices; see "Why 95 and not
  100". If it reads far under the Console, pacing is too generous by that factor until the budget is lowered.
- **Input diversity is unmeasured** and gives up the briefing's screening for one member; see its section.
- **Structured output uses a deprecated parameter.** litellm sends a schema as the top-level `output_format`, which
  the API accepts only together with the `structured-outputs-2025-11-13` beta header; the current form is
  `output_config.format` with no header. litellm does send the header, and a test now pins that, so the path works
  today and a litellm upgrade that drops the header fails CI first. Should Anthropic retire the parameter, both
  affected roles have a fallback: the page extractor drops to the free BM25 digest and the schema parser drops to the
  free-text parser.
- **Refusals.** When a model declines to answer (`stop_reason: refusal`; the classifiers cover topics such as
  biology and cyber, which tournament questions do touch) that member is dropped. Anthropic's server-side `fallbacks`
  parameter was not enabled because it needs a beta header that cannot be tested offline. When all three refuse, the
  question is tried at most three times ("Attempt memory").
- **Rate limits on a new account.** Six questions at once means up to six concurrent calls per model. A new Console
  organization on promotional credits starts at the lowest rate-limit tier. A forecaster or summarizer call that
  gets a fast 429 is retried three times over about 40 seconds (`llm_retry.is_broadly_retryable`), and the web search
  call three times over about a minute. A limit that stays hit for longer than that drops the member or the search
  for that question.
- **Every cost figure here is an estimate.** The first real week sets the cost.

## Files

- `metaculus_bot/constants.py`: `ROSTER_PROFILE`, support models, `ANTHROPIC_DIRECT_FORCED_OFF_FLAGS`,
  `ANTHROPIC_DIRECT_MODEL_MAP_BACKFILL`, the `ANTHROPIC_SEARCH_*` settings, `MAX_QUESTIONS_PER_RUN`, and the pacing,
  attempt-memory, preflight and input-diversity settings.
- `metaculus_bot/llm_configs.py`: the three-member roster, the Fable effort override, the profile's support roles,
  the pacing drop order and the backtest arms.
- `metaculus_bot/spend_pacing.py`: the ledger, the pacing decision and its application.
- `metaculus_bot/attempt_memory.py`: the per-question attempt cap.
- `metaculus_bot/account_preflight.py`: the one-call account check before a run starts any question.
- `metaculus_bot/state_files.py`: reading, merging and writing the two files that outlive a run.
- `metaculus_bot/forecaster.py`: where the attempt cap, the preflight and the raw-news bundle meet the pipeline.
- `scripts/cronjob_dispatch_setup.py`: the idempotent cron-job.org setup (`--profile anthropic_direct --repo
  <owner>/<name>`), the primary trigger.
- `scripts/forecast_chain.py`: the opt-in self-dispatch chain's one link (off unless `FORECAST_CHAIN_ENABLED=true`).
- `metaculus_bot/benchmark/bot_factory.py`, `metaculus_bot/backtest/leakage.py`: the profile's backtest arms and
  leakage detector.
- `metaculus_bot/fallback_openrouter.py`: `build_direct_anthropic_llm`, which translates the OpenRouter-shaped
  parameters (`reasoning`, `extra_body`) into what Anthropic accepts, and `ensure_direct_anthropic_model_map`.
- `metaculus_bot/research/providers.py`: `anthropic_search_provider` and its tool definition.
- `metaculus_bot/research/orchestrator.py`: where the search provider joins the provider list, and where the
  raw-news bundle is assembled.
- `metaculus_bot/credit_telemetry.py`: dollars for direct calls in the role ledger.
- `metaculus_bot/cli.py`: the `PERSONAL_ANT_KEY` check, the `MAX_QUESTIONS_PER_RUN` read, and the pacing decision
  and ledger write around the run.
- `tests/test_anthropic_direct_profile.py`, `tests/test_anthropic_search_provider.py`,
  `tests/test_spend_pacing.py`, `tests/test_attempt_memory.py`, `tests/test_account_preflight.py`,
  `tests/test_raw_news_forecaster.py`, `tests/test_forecast_chain.py`, `tests/test_cronjob_dispatch_setup.py`,
  `tests/test_anthropic_direct_backtest.py`,
  `tests/anthropic_direct_fakes.py`: the profile's tests and their offline doubles. The workflow's wiring is pinned
  in `tests/test_workflow_reliability.py`.
