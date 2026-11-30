#!/usr/bin/env python3
"""Opt-in fallback trigger: keep a bot workflow covered without an external scheduler.

GitHub delivered about a fifth of this repository's scheduled firings, with gaps of up to 3.5
hours (docs/operations.md "Scheduling reliability"), against a tournament question window of
exactly 3 hours. The primary fix is an external scheduler (cron-job.org, set up by
scripts/cronjob_dispatch_setup.py). This is the fallback for a fork that cannot use one: the last
job of a run waits for the next slot and then starts the same workflow again through the
``workflow_dispatch`` API with the run's own ``GITHUB_TOKEN`` (``actions: write``).
``workflow_dispatch`` is one of the two events a ``GITHUB_TOKEN`` is allowed to trigger. The cron
stays as the backstop that restarts a broken chain.

It is OFF unless ``FORECAST_CHAIN_ENABLED=true`` (a repository variable; the workflow skips the
job otherwise, and this script refuses on its own as well). The waiting job keeps a runner asleep
almost around the clock, about 43,000 runner-minutes a month: billed on a private repository and,
even on a public one, the kind of usage GitHub may treat as Actions abuse.

What keeps the chain from running away or wasting runner minutes:

* The workflow's concurrency group allows one running and one pending run, so links cannot pile
  up however many triggers arrive.
* A link never dispatches before ``FORECAST_CHAIN_INTERVAL_MINUTES`` have passed since its bot
  job started, so the chain starts at most as many bot runs an hour as the cron already asks for.
* A link that sees another run of the workflow already queued (a delivered cron firing, a manual
  dispatch) stops without dispatching: that run takes over, and nothing gets cancelled.
* Anything but ``FORECAST_CHAIN_ENABLED=true`` stops it before any API call, as does disabling
  the workflow by hand. A workflow GitHub disabled for 60 days of repository inactivity is
  re-enabled, because that would otherwise end the chain and the cron together.
* It continues only from the default branch.

Every read that only informs a guard is advisory: when it fails the link carries on and
dispatches, because a missed dispatch costs forecasts and an extra one costs a cancelled run.
Only the dispatch itself is retried and, when it keeps failing, fails the job so the break is
visible. No LLM call, no Metaculus call, no secret beyond the job's own token.

Usage (from the workflow; reads its settings from the environment):
    python3 scripts/forecast_chain.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

ENABLED_ENV = "FORECAST_CHAIN_ENABLED"
INTERVAL_MINUTES_ENV = "FORECAST_CHAIN_INTERVAL_MINUTES"
WORKFLOW_FILE_ENV = "FORECAST_CHAIN_WORKFLOW_FILE"
RUN_STARTED_EPOCH_ENV = "FORECAST_CHAIN_RUN_STARTED_EPOCH"

DEFAULT_INTERVAL_MINUTES = 15
# Below 5 minutes the chain would poll faster than any question window needs; above 30 a single
# lost link plus a cron gap starts to threaten a 3-hour window.
MIN_INTERVAL_MINUTES = 5
MAX_INTERVAL_MINUTES = 30
# The shortest wait before a dispatch, for a bot run that itself outlasted the interval.
MIN_GAP_SECONDS = 60
# How often a waiting link looks for a queued run to hand over to: 60 reads an hour, far inside
# the 1,000 requests an hour a GITHUB_TOKEN gets.
POLL_SECONDS = 60
GH_CALL_TIMEOUT_SECONDS = 30
DISPATCH_BACKOFFS_SECONDS: tuple[int, ...] = (5, 20, 60)
RECENT_RUNS_PER_PAGE = 20

STATE_DISABLED_MANUALLY = "disabled_manually"
STATE_DISABLED_INACTIVITY = "disabled_inactivity"
RUN_STATUS_COMPLETED = "completed"

LOG_PREFIX = "FORECAST_CHAIN:"

GitHubApi = Callable[..., Any]


class GitHubApiError(RuntimeError):
    """A ``gh api`` call failed or returned something that is not JSON."""


@dataclass(frozen=True)
class ChainConfig:
    repo: str
    workflow_file: str
    run_id: int
    ref_name: str
    interval_seconds: int
    run_started_epoch: float
    enabled_override: str  # the FORECAST_CHAIN_ENABLED value, lower-cased; only "true" chains


def gh_api(method: str, path: str, fields: Mapping[str, str] | None = None) -> Any:
    """One GitHub REST call through the runner's ``gh``; parsed JSON, or None for an empty body."""
    cmd = ["gh", "api", "--method", method, path]
    for key, value in (fields or {}).items():
        cmd += ["-f", f"{key}={value}"]
    try:
        # S603/S607: fixed `gh api` argv, no shell; gh is resolved from the runner's PATH.
        result = subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, check=False, timeout=GH_CALL_TIMEOUT_SECONDS
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitHubApiError(f"{method} {path}: {type(exc).__name__}: {exc}") from exc
    if result.returncode != 0:
        raise GitHubApiError(f"{method} {path}: exit {result.returncode}: {result.stderr.strip()}")
    body = result.stdout.strip()
    if not body:
        return None
    try:
        return json.loads(body)
    except ValueError as exc:
        raise GitHubApiError(f"{method} {path}: response is not JSON") from exc


def _log(message: str) -> None:
    print(f"{LOG_PREFIX} {message}", flush=True)


def interval_seconds_from(raw: str | None) -> int:
    """The chain interval in seconds; a missing, malformed or out-of-range value falls back or is clamped.

    Deliberately not fail-shut: a typo in a repository variable must not end the chain.
    """
    text = (raw or "").strip()
    try:
        minutes = int(text) if text else DEFAULT_INTERVAL_MINUTES
    except ValueError:
        _log(f"{INTERVAL_MINUTES_ENV}={text!r} is not an integer; using {DEFAULT_INTERVAL_MINUTES}")
        minutes = DEFAULT_INTERVAL_MINUTES
    clamped = min(max(minutes, MIN_INTERVAL_MINUTES), MAX_INTERVAL_MINUTES)
    if clamped != minutes:
        _log(
            f"{INTERVAL_MINUTES_ENV}={minutes} is outside {MIN_INTERVAL_MINUTES}-{MAX_INTERVAL_MINUTES}; using {clamped}"
        )
    return clamped * 60


def config_from_env(env: Mapping[str, str], *, now: float) -> ChainConfig:
    """Read one link's settings. The bot job's start falls back to ``now`` when it never reported one."""
    try:
        started = float(env.get(RUN_STARTED_EPOCH_ENV, "").strip() or now)
    except ValueError:
        started = now
    # A start in the future (clock skew between runners) would stretch the wait; bound it to now.
    started = min(started, now)
    return ChainConfig(
        repo=env["GITHUB_REPOSITORY"],
        workflow_file=env[WORKFLOW_FILE_ENV],
        run_id=int(env["GITHUB_RUN_ID"]),
        ref_name=env["GITHUB_REF_NAME"],
        interval_seconds=interval_seconds_from(env.get(INTERVAL_MINUTES_ENV)),
        run_started_epoch=started,
        enabled_override=env.get(ENABLED_ENV, "").strip().lower(),
    )


def _advisory(api: GitHubApi, method: str, path: str) -> Any:
    """A read that only informs a guard: a failure logs and reads as unknown (None)."""
    try:
        return api(method, path)
    except GitHubApiError as exc:
        _log(f"advisory read failed, continuing without it: {exc}")
        return None


def reason_not_to_chain(config: ChainConfig, api: GitHubApi) -> str | None:
    """Why this run must not continue the chain at all, or None when it may."""
    if config.enabled_override != "true":
        shown = config.enabled_override or "unset"
        return (
            f"{ENABLED_ENV} is {shown!r}, and the chain is opt-in ({ENABLED_ENV}=true): cron-job.org is the "
            "primary trigger and the cron the backstop"
        )
    repo_info = _advisory(api, "GET", f"repos/{config.repo}")
    if not isinstance(repo_info, dict):
        return None
    default_branch = repo_info.get("default_branch")
    if default_branch and config.ref_name != default_branch:
        return f"this run is on {config.ref_name!r}, not the default branch {default_branch!r}"
    return None


def other_active_run_ids(config: ChainConfig, api: GitHubApi) -> list[int]:
    """Ids of this workflow's other runs that have not completed (queued or pending behind this one)."""
    payload = _advisory(
        api,
        "GET",
        f"repos/{config.repo}/actions/workflows/{config.workflow_file}/runs?per_page={RECENT_RUNS_PER_PAGE}",
    )
    runs = payload.get("workflow_runs") if isinstance(payload, dict) else None
    if not isinstance(runs, list):
        return []
    return [
        run["id"]
        for run in runs
        if isinstance(run, dict)
        and isinstance(run.get("id"), int)
        and run["id"] != config.run_id
        and run.get("status") != RUN_STATUS_COMPLETED
    ]


def wait_for_slot(
    config: ChainConfig,
    api: GitHubApi,
    *,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> int | None:
    """Wait until this link may dispatch. Returns the id of a queued run that takes over, else None.

    The slot is ``interval_seconds`` after the bot job started, and never sooner than
    ``MIN_GAP_SECONDS`` from now. The queue is read before every sleep and once more at the slot,
    so a run that arrives while this link waits is handed the chain within one poll.
    """
    slot = max(config.run_started_epoch + config.interval_seconds, now() + MIN_GAP_SECONDS)
    _log(f"waiting {max(0.0, slot - now()):.0f}s for the next slot (interval {config.interval_seconds}s)")
    while True:
        queued = other_active_run_ids(config, api)
        if queued:
            return queued[0]
        remaining = slot - now()
        if remaining <= 0:
            return None
        sleep(min(POLL_SECONDS, remaining))


def start_next_run(config: ChainConfig, api: GitHubApi, *, sleep: Callable[[float], None] = time.sleep) -> bool:
    """Dispatch the next run. False when the workflow was disabled by hand; raises when the dispatch keeps failing."""
    workflow_path = f"repos/{config.repo}/actions/workflows/{config.workflow_file}"
    workflow = _advisory(api, "GET", workflow_path)
    state = workflow.get("state") if isinstance(workflow, dict) else None
    if state == STATE_DISABLED_MANUALLY:
        _log("the workflow was disabled by hand; not dispatching")
        return False
    if state == STATE_DISABLED_INACTIVITY:
        _log("GitHub disabled the workflow for repository inactivity; re-enabling it")
        try:
            api("PUT", f"{workflow_path}/enable")
        except GitHubApiError as exc:
            _log(f"re-enable failed, trying the dispatch anyway: {exc}")
    last_error: GitHubApiError | None = None
    for attempt, backoff in enumerate((0, *DISPATCH_BACKOFFS_SECONDS), start=1):
        if backoff:
            sleep(backoff)
        try:
            api("POST", f"{workflow_path}/dispatches", {"ref": config.ref_name})
        except GitHubApiError as exc:
            last_error = exc
            _log(f"dispatch attempt {attempt} failed: {exc}")
            continue
        _log(f"dispatched the next run of {config.workflow_file} on {config.ref_name!r}")
        return True
    assert last_error is not None
    raise last_error


def run_link(
    config: ChainConfig,
    api: GitHubApi,
    *,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """One link of the chain. Returns what it did: ``skipped``, ``handed_over`` or ``dispatched``."""
    reason = reason_not_to_chain(config, api)
    if reason is not None:
        _log(f"not chaining: {reason}")
        return "skipped"
    successor = wait_for_slot(config, api, now=now, sleep=sleep)
    if successor is not None:
        _log(f"run {successor} is already queued and takes over; not dispatching")
        return "handed_over"
    return "dispatched" if start_next_run(config, api, sleep=sleep) else "skipped"


def main() -> None:
    config = config_from_env(os.environ, now=time.time())
    try:
        outcome = run_link(config, gh_api)
    except GitHubApiError as exc:
        _log(f"could not start the next run; the cron schedule is now the only trigger: {exc}")
        sys.exit(1)
    _log(f"outcome={outcome}")


if __name__ == "__main__":
    main()
