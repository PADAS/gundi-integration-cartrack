import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, NamedTuple, Optional, Set, Tuple
from urllib.parse import urlparse

import httpx
import pydantic
import stamina
from gundi_core.events import LogLevel
from gundi_core.schemas.v2 import Integration

from app import settings
from app.services.action_scheduler import crontab_schedule
from app.services.activity_logger import activity_logger, ephemeral_run, log_action_activity
from app.services.errors import (
    IntegrationAuthError,
    IntegrationBadResponseError,
    IntegrationConfigurationError,
    IntegrationConnectionError,
    IntegrationError,
    IntegrationRateLimitError,
)
from app.services.gundi import send_observations_to_gundi
from app.services.state import IntegrationStateManager
from app.services.url_policy import validate_outbound_url
from app.services.utils import find_config_for_action
from . import client
from .client import CartrackBadResponse, CartrackError, CartrackRequestRejected, RouteItem
from .configurations import AuthenticateConfig, PullObservationsConfig
from .core import action_title

logger = logging.getLogger(__name__)

state_manager = IntegrationStateManager()

PULL_OBSERVATIONS_ACTION_ID = "pull_observations"
# Per-vehicle state, apart from the cursor: how far the Fleet API's events have been read for a vehicle,
# and which status fix it had then.
CHECKED_THROUGH_ACTION_ID = "pull_observations_checked_through"

# CarTrack failures worth retrying within a run: it did not answer, or the connection broke
# (timeouts, refused or reset connections, protocol errors), or its body arrived garbled (a broken
# compressed stream). Every CarTrack call is a GET.
TRANSPORT_ERRORS = (httpx.TransportError, httpx.DecodingError)
# Not worth retrying: the URL itself is unusable (e.g. no https:// scheme), so every attempt fails alike.
BAD_URL_ERRORS = (httpx.UnsupportedProtocol, httpx.InvalidURL)
RETRY_ATTEMPTS = 4
# Event pages are slow (see client.FLEET_EVENTS_TIMEOUT), so fewer attempts keep one page's
# worst case (about 3.5 minutes) well inside the runner's limit for the whole run.
FLEET_EVENTS_RETRY_ATTEMPTS = 3
RETRY_WAIT = dict(wait_initial=1.0, wait_max=10.0)
# Allowance for the waits between attempts, on top of the attempts themselves.
RETRY_WAIT_ALLOWANCE_SECONDS = 30
# The lock outlives the runner's limit for a run, after which the runner cancels it. So a run's lock
# never expires while the run is alive, and the run never releases a lock a later run has taken.
RUN_LOCK_TTL_MARGIN_SECONDS = 60
# Time left for releasing the lock: the Redis retries of the delete (REDIS_RETRY) wait about 30 s in all.
RUN_LOCK_RELEASE_SECONDS = 45
# Each run stops this far short of now, so events CarTrack is still taking in (which would shift
# event pages between requests) are read on the next run rather than half-read on this one.
SETTLE_MARGIN = timedelta(minutes=1)
# How far ahead of now a time from CarTrack may be and still be taken as a clock running a little fast.
# A point dated further ahead is skipped, as its time would carry the vehicle's cursor past every
# real position until then; a status fix further ahead counts as read once a run is through.
CLOCK_AHEAD_ALLOWANCE = timedelta(minutes=15)
# How long the end-of-run warnings may take when the run has failed or is being cancelled.
REPORT_TIMEOUT_SECONDS = 10
# Held while a pull runs, so a run that outlasts the 5-minute schedule is not overlapped by the next.
RUN_LOCK_SOURCE_ID = "__pull_observations_run_lock__"

# Window per get_simple_route request.
LEGACY_API_WINDOW = timedelta(minutes=60)
# Kept small on purpose: large event responses from CarTrack arrive slowly or fail with HTTP 500.
FLEET_API_WINDOW = timedelta(minutes=15)
# A vehicle read again is read from its cursor, but no further back than this before where its last
# read stopped, rather than over the whole lookback each time it reports a fix that is not a position.
# It leaves room for positions CarTrack takes in late (e.g. a vehicle uploading what it stored while out
# of coverage) that are newer than the cursor. Known limits: such positions more than this before the
# last read are not requested, and positions older than the cursor are never sent, however far back.
REREAD_ALLOWANCE = timedelta(minutes=60)
FLEET_API_PAGE_SIZE = 200
# How many pages of one window are read when CarTrack gives no page count (see client.FleetEventsPage).
MAX_UNCOUNTED_EVENT_PAGES = 50
# How long after a window has passed a vehicle's status fix its event still counts as possibly to
# come: CarTrack may show a fix in the status before the matching event can be read.
FIX_EVENT_GRACE = timedelta(minutes=15)
# Vehicles whose routes are fetched at once on the legacy API.
VEHICLE_CONCURRENCY = 10
OBSERVATIONS_BATCH_SIZE = 200


class CartrackUnreachable(CartrackError):
    """CarTrack could not be reached, after retries.

    Raised in place of the transport error so that only failures of CarTrack calls are reported
    as CarTrack's: the Gundi client raises the same httpx errors when Gundi is unreachable.
    """

    def __init__(self, error: Exception):
        self.error = error
        super().__init__(f"Could not reach CarTrack: {type(error).__name__}")


class CartrackBadUrl(CartrackError):
    """The CarTrack API URL cannot be requested at all (e.g. it lacks https://)."""

    def __init__(self, error: Exception):
        self.error = error
        super().__init__("The CarTrack API URL is not usable: it must be a full URL starting with https:// "
                         "(e.g. https://fleetapi-za.cartrack.com/rest).")


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, CartrackRequestRejected):
        # CarTrack's own faults and throttling can pass: large event responses are known to fail
        # with HTTP 500 now and then. Other statuses (e.g. 401, 404) would only repeat.
        return error.status_code >= 500 or error.status_code == 429
    return isinstance(error, TRANSPORT_ERRORS) and not isinstance(error, BAD_URL_ERRORS)


async def _call_with_retries(func, *args, attempts: int = RETRY_ATTEMPTS,
                             request_timeout: httpx.Timeout = client.DEFAULT_TIMEOUT, **kwargs):
    """Call a CarTrack client function, retrying when CarTrack cannot be reached.

    stamina's timeout is a budget for all attempts together, so it is sized from the request's own
    timeout: a smaller budget would be spent by the first slow attempt and leave none for a retry.
    The size is approximate: it leaves out httpx's write and pool timeouts, which hardly apply here
    (every call is a GET on a fresh client).
    """
    budget = attempts * (request_timeout.read + request_timeout.connect) + RETRY_WAIT_ALLOWANCE_SECONDS
    try:
        async for attempt in stamina.retry_context(on=_is_retryable, attempts=attempts, timeout=budget,
                                                   **RETRY_WAIT):
            with attempt:
                return await func(*args, **kwargs)
    except BAD_URL_ERRORS as e:
        raise CartrackBadUrl(e) from e
    except TRANSPORT_ERRORS as e:
        raise CartrackUnreachable(e) from e
    except httpx.RequestError as e:
        # Any other error httpx raises while taking in the answer leaves it unusable.
        what = func.__name__.removeprefix("get_").removeprefix("check_").replace("_", " ")
        raise CartrackBadResponse(what=what, reason=str(e)) from e


def _as_integration_error(error: CartrackError) -> IntegrationError:
    if isinstance(error, CartrackRequestRejected):
        if error.credentials_rejected:
            return IntegrationAuthError(str(error), status_code=error.status_code)
        if error.status_code == 429:
            return IntegrationRateLimitError(str(error), status_code=error.status_code)
        return IntegrationBadResponseError(str(error), status_code=error.status_code)
    if isinstance(error, CartrackBadResponse):
        return IntegrationBadResponseError(str(error))
    if isinstance(error, CartrackUnreachable):
        return IntegrationConnectionError(str(error))
    if isinstance(error, CartrackBadUrl):
        return IntegrationConfigurationError(str(error))
    return IntegrationError(str(error))


def _get_credentials(integration: Integration, auth_config: Optional[AuthenticateConfig] = None) -> Tuple[str, str, str]:
    """The CarTrack API root, login and password for an integration."""
    if auth_config is None:
        stored = find_config_for_action(configurations=integration.configurations, action_id="auth")
        if not stored:
            raise IntegrationConfigurationError(
                "The integration has no CarTrack credentials: set the login and password in its Authentication settings.")
        try:
            auth_config = AuthenticateConfig.parse_obj(stored.data)
        except pydantic.ValidationError as e:
            # Name the fields only: the error text can echo the values, password included.
            fields = sorted({".".join(str(part) for part in error["loc"]) for error in e.errors()})
            raise IntegrationConfigurationError(
                f"The integration's Authentication settings are invalid ({', '.join(fields)}): "
                "correct them in its Authentication settings.") from None
    # The Connection URL in the Authentication settings wins; the integration's base URL is the fallback.
    base_url = (auth_config.connection_url or integration.base_url or "").strip()
    if not base_url:
        raise IntegrationConfigurationError(
            "The integration has no CarTrack API URL: set the Connection URL in its Authentication settings, "
            "or the integration's base URL (e.g. https://fleetapi-za.cartrack.com/rest).")
    # Every request carries the login and API key as HTTP Basic auth, so whichever URL is used must be
    # https. The Connection URL's validator already ensures it; this covers the base URL fallback.
    parsed = urlparse(base_url)
    if parsed.scheme.lower() != "https":
        raise IntegrationConfigurationError(
            "The CarTrack API URL must be a full URL starting with https:// "
            "(e.g. https://fleetapi-za.cartrack.com/rest): check the integration's base URL.")
    if parsed.query or parsed.fragment:
        # Endpoint paths are appended to it, so they would land after the query string.
        raise IntegrationConfigurationError(
            "The CarTrack API URL must be the API root, without a ?query or #fragment: "
            "check the integration's base URL.")
    return base_url, auth_config.username, auth_config.password.get_secret_value()


async def _check_draft_connection_url(auth_config: AuthenticateConfig):
    """Apply the runner's outbound URL policy for drafts to the Connection URL.

    On a draft (ephemeral) run the runner checks only the draft's base_url, but the Connection URL
    in the submitted Authentication settings takes precedence over it and is just as
    request-controlled. Saved integrations are left alone, as the runner leaves their base_url.
    Raises ValueError, with text that names only the host and resolved address, when refused.
    """
    if not (auth_config.connection_url and ephemeral_run.get()
            and settings.EPHEMERAL_BASE_URL_BLOCK_PRIVATE_ADDRESSES):
        return
    await validate_outbound_url(str(auth_config.connection_url),
                                allowlist=settings.EPHEMERAL_BASE_URL_ALLOWLIST, what="Connection URL")


@action_title("Authentication")
async def action_auth(integration: Integration, action_config: AuthenticateConfig):
    try:
        base_url, username, password = _get_credentials(integration, auth_config=action_config)
    except IntegrationConfigurationError as e:
        return {"valid_credentials": False, "error": e.message}
    try:
        await _check_draft_connection_url(action_config)
    except ValueError as e:
        return {"valid_credentials": False, "error": str(e)}
    try:
        api, vehicle_count = await _call_with_retries(client.check_credentials, base_url, username, password)
    except CartrackRequestRejected as e:
        if e.credentials_rejected:
            return {"valid_credentials": False, "error": str(e)}
        raise _as_integration_error(e) from e
    except CartrackBadUrl as e:
        return {"valid_credentials": False, "error": str(e)}
    except CartrackError as e:
        raise _as_integration_error(e) from e
    return {"valid_credentials": True, "api": api, "vehicle_count": vehicle_count}


@crontab_schedule("*/5 * * * *")
@activity_logger()
async def action_pull_observations(integration: Integration, action_config: PullObservationsConfig):
    base_url, username, password = _get_credentials(integration)
    integration_id = str(integration.id)
    # A run may take up to MAX_ACTION_EXECUTION_TIME, longer than the schedule's 5 minutes. Two runs
    # at once would read the same cursors and send the same positions twice, so the later one stands
    # down. The TTL frees the lock should a run die without releasing it.
    locked_at = time.monotonic()
    if not await state_manager.set_if_absent(integration_id, PULL_OBSERVATIONS_ACTION_ID,
                                             ttl_seconds=settings.MAX_ACTION_EXECUTION_TIME
                                             + RUN_LOCK_TTL_MARGIN_SECONDS,
                                             source_id=RUN_LOCK_SOURCE_ID):
        logger.info("A previous pull for integration %s is still running; skipping this run.", integration_id)
        return {"skipped": "A previous pull for this integration is still running."}
    try:
        return await _pull_observations(integration_id, base_url, username, password,
                                        lookback_minutes=action_config.lookback_minutes,
                                        subject_type=action_config.subject_type)
    finally:
        try:
            # The lock holds no owner, so only release it while it cannot expire before the delete is
            # done: later, a later run may hold the lock, and deleting it would let a third run overlap
            # that one. That still covers a run the runner cancels at its limit, whose clean-up takes
            # a few seconds past it.
            release_by = settings.MAX_ACTION_EXECUTION_TIME + RUN_LOCK_TTL_MARGIN_SECONDS - RUN_LOCK_RELEASE_SECONDS
            if time.monotonic() - locked_at < release_by:
                await state_manager.delete_state(integration_id, PULL_OBSERVATIONS_ACTION_ID,
                                                 source_id=RUN_LOCK_SOURCE_ID)
            else:
                logger.info("Pull for integration %s outran its time limit; its lock is left to expire.",
                            integration_id)
        except Exception:
            # Keep the run's own result or error. The lock's TTL frees it anyway.
            logger.exception("Could not release the pull lock for integration %s; it expires on its own.",
                             integration_id)


async def _pull_observations(integration_id: str, base_url: str, username: str, password: str, *,
                             lookback_minutes: int, subject_type: Optional[str] = None) -> dict:
    end_at = datetime.now(tz=timezone.utc) - SETTLE_MARGIN
    puller = _ObservationsPuller(integration_id=integration_id, base_url=base_url, username=username,
                                 password=password, end_at=end_at,
                                 lookback_limit=end_at - timedelta(minutes=lookback_minutes),
                                 subject_type=subject_type)
    # Only CarTrack's failures are mapped here. Errors from sending to Gundi pass through unchanged,
    # so they are not reported as CarTrack being unreachable.
    try:
        try:
            vehicles = await _call_with_retries(client.get_vehicle_list, base_url, username, password)
        except CartrackRequestRejected as e:
            if not e.credentials_rejected:
                raise
            # Some API keys may not use the legacy endpoints but can use the newer Fleet API,
            # so try that before reporting the credentials as bad.
            logger.info("Legacy CarTrack API refused the credentials (HTTP %s), trying the Fleet API.",
                        e.status_code)
            return await puller.pull_from_fleet_api()
        return await puller.pull_from_legacy_api(vehicles)
    except CartrackError as e:
        raise _as_integration_error(e) from e
    finally:
        # Also when the run fails: a count of unreadable points may be what shows CarTrack changed
        # its format, while the error reported is only the request that failed after it.
        try:
            # Bounded, as this also runs when the runner cancels the run at its time limit.
            await asyncio.wait_for(puller.report_skipped_points(), timeout=REPORT_TIMEOUT_SECONDS)
        except Exception:
            logger.exception("Could not report the skipped CarTrack points for integration %s.", integration_id)


class ReadProgress(NamedTuple):
    """How far a vehicle's positions have been read, beyond its cursor."""
    # Where the last read stopped.
    checked_through: Optional[datetime] = None
    # The Fleet API status fix counted as read.
    fix: Optional[datetime] = None
    # Whether that read reached the end of its run. Until one has, the vehicle is still catching up
    # and carries on from where it stopped, without the re-read allowance (see REREAD_ALLOWANCE).
    caught_up: bool = True


class _ObservationsPuller:
    """One run of pull_observations for one integration."""

    def __init__(self, *, integration_id: str, base_url: str, username: str, password: str,
                 end_at: datetime, lookback_limit: datetime, subject_type: Optional[str] = None):
        self.integration_id = integration_id
        self.subject_type = subject_type
        self.base_url = base_url
        self.username = username
        self.password = password
        self.end_at = end_at
        self.lookback_limit = lookback_limit
        # Records CarTrack sent that could not be read, and points dated too far in the future to be
        # believed; both are reported once at the end of the run.
        self.unreadable_points = 0
        # Per registration, the times of the points skipped (a set: windows and pages can repeat one).
        self.future_points: Dict[str, Set[datetime]] = {}
        # Fleet API windows whose events ran past MAX_UNCOUNTED_EVENT_PAGES without a page count.
        self.capped_windows: List[Tuple[datetime, datetime]] = []
        self.latest_believable = end_at + SETTLE_MARGIN + CLOCK_AHEAD_ALLOWANCE

    async def report_skipped_points(self):
        if self.capped_windows:
            await self.warn(f"CarTrack gave no page count for the events of {len(self.capped_windows)} windows, "
                            f"which ran to {MAX_UNCOUNTED_EVENT_PAGES} pages without an empty one; any events "
                            "past those pages were not read, and are skipped for good",
                            {"windows": [f"{start.isoformat()} to {end.isoformat()}"
                                         for start, end in self.capped_windows[:20]]})
        if self.unreadable_points:
            await self.warn(f"{self.unreadable_points} track points from CarTrack could not be read or had "
                            "coordinates out of range, and were skipped. If every point is affected, CarTrack "
                            "may have changed its response format")
        if self.future_points:
            count = sum(len(times) for times in self.future_points.values())
            await self.warn(f"{count} track points from CarTrack are dated more than "
                            f"{int(CLOCK_AHEAD_ALLOWANCE.total_seconds() // 60)} minutes in the future and were "
                            "skipped. A tracker's clock may be wrong: its points are skipped until it is fixed",
                            {"registrations": {registration: max(times).isoformat() for registration, times
                                               in sorted(self.future_points.items())[:20]}})

    def believable(self, item: RouteItem) -> bool:
        """Whether a point is not dated too far in the future; those that are, are counted."""
        if item.o_event_ts <= self.latest_believable:
            return True
        self.future_points.setdefault(item.o_registration, set()).add(item.o_event_ts)
        return False

    # Per-vehicle cursor: the time of the latest position sent to Gundi.

    async def load_cursor(self, registration: str) -> Optional[datetime]:
        state = await state_manager.get_state(self.integration_id, PULL_OBSERVATIONS_ACTION_ID, source_id=registration)
        try:
            cursor = datetime.fromisoformat(state["latest_recorded_at"])
        except (KeyError, TypeError, ValueError):
            return None
        return cursor if cursor.tzinfo else cursor.replace(tzinfo=timezone.utc)

    async def save_cursor(self, registration: str, latest_recorded_at: datetime):
        await state_manager.set_state(self.integration_id, PULL_OBSERVATIONS_ACTION_ID,
                                      {"latest_recorded_at": latest_recorded_at.isoformat()},
                                      source_id=registration)

    # How far the Fleet API's events have been read for a vehicle. Its cursor alone cannot say: a
    # vehicle whose status shows no usable fix, or a fix that is not a position (e.g. an ignition
    # change), counts as outstanding while no event moves its cursor, and would otherwise hold every
    # run's start back at its cursor or the lookback limit.

    async def load_read_progress(self, registration: str) -> ReadProgress:
        state = await state_manager.get_state(self.integration_id, CHECKED_THROUGH_ACTION_ID,
                                              source_id=registration)
        return ReadProgress(_read_time(state, "checked_through"), _read_time(state, "fix"),
                            state.get("caught_up") is not False)

    async def save_read_progress(self, registration: str, previous: ReadProgress, checked_through: datetime,
                                 fix: Optional[datetime]) -> ReadProgress:
        """Save where a read of a vehicle stopped, never moving it back from `previous` (a read can start
        before the last one stopped), and the fix it reached, keeping the previous one when it reached
        none; return what was saved. A fix reached is saved even if older than the previous one, as
        CarTrack may correct a fix backwards: keeping the newer one would hide every fix until then."""
        if previous.checked_through is not None and previous.checked_through >= checked_through:
            checked_through, caught_up = previous.checked_through, previous.caught_up
        else:
            # Within the allowance of the run's end: the next run's re-read then covers the rest, so
            # a run that fails near its end keeps the allowance rather than resume exactly here.
            caught_up = checked_through >= self.end_at - REREAD_ALLOWANCE
        progress = ReadProgress(checked_through, fix or previous.fix, caught_up)
        await state_manager.set_state(self.integration_id, CHECKED_THROUGH_ACTION_ID,
                                      {"checked_through": progress.checked_through.isoformat(),
                                       "fix": progress.fix.isoformat() if progress.fix else None,
                                       "caught_up": progress.caught_up}, source_id=registration)
        return progress

    async def start_reread(self, registration: str, progress: ReadProgress, read_from: datetime) -> ReadProgress:
        """Before a read that starts behind where the last one stopped, save the vehicle as catching
        up: should this read stop before it gets back there (failed, or cancelled at the time limit),
        the next one resumes there rather than re-read the same span again, which could repeat for good."""
        if not progress.caught_up or progress.checked_through is None or read_from >= progress.checked_through:
            return progress
        progress = progress._replace(caught_up=False)
        await state_manager.set_state(self.integration_id, CHECKED_THROUGH_ACTION_ID,
                                      {"checked_through": progress.checked_through.isoformat(),
                                       "fix": progress.fix.isoformat() if progress.fix else None,
                                       "caught_up": False}, source_id=registration)
        return progress

    async def send(self, registration: str, vehicle_id: Optional[str], route_items: List[RouteItem]) -> int:
        """Send a vehicle's positions to Gundi, oldest first, moving its cursor after each batch, so a
        batch that fails does not have the ones before it sent again on the next run."""
        route_items = sorted(route_items, key=lambda item: item.o_event_ts)
        for start in range(0, len(route_items), OBSERVATIONS_BATCH_SIZE):
            batch = route_items[start:start + OBSERVATIONS_BATCH_SIZE]
            observations = [_to_observation(registration=registration, vehicle_id=vehicle_id, route_item=item,
                                            subject_type=self.subject_type)
                            for item in batch]
            await send_observations_to_gundi(observations=observations, integration_id=self.integration_id)
            # Up to the batch's newest time, unless the next batch holds another position at that time
            # (same time, other place): the cursor would then skip it should the next batch fail.
            following = route_items[start + len(batch)] if start + len(batch) < len(route_items) else None
            sent_through = [item.o_event_ts for item in batch
                            if following is None or item.o_event_ts < following.o_event_ts]
            if sent_through:
                await self.save_cursor(registration, sent_through[-1])
        return len(route_items)

    async def warn(self, title: str, data: dict = None):
        await log_action_activity(integration_id=self.integration_id, action_id=PULL_OBSERVATIONS_ACTION_ID,
                                  level=LogLevel.WARNING, title=title, data=data or {})

    async def unique_by_registration(self, vehicles: list, registration_of) -> list:
        """The vehicles with one per registration, keeping the first; warns about the rest.

        Positions are sent with the registration as their source and cursors are kept per
        registration (as the Gundi v1 connector did), so two vehicles sharing one cannot be told apart.
        """
        unique, duplicates = {}, set()
        for vehicle in vehicles:
            registration = registration_of(vehicle)
            if registration in unique:
                duplicates.add(registration)
            else:
                unique[registration] = vehicle
        if duplicates:
            await self.warn(f"{len(duplicates)} registrations are used by more than one CarTrack vehicle; "
                            "only the first vehicle with each is pulled",
                            {"registrations": sorted(duplicates)[:20]})
        return list(unique.values())

    # Legacy API: one get_simple_route call per vehicle and window.

    async def pull_from_legacy_api(self, vehicles: client.Parsed) -> dict:
        if vehicles.unreadable:
            await self.warn(f"{vehicles.unreadable} records in the CarTrack vehicle list have no usable "
                            "registration and were skipped")
        vehicles = await self.unique_by_registration(vehicles, lambda v: v.out_registration)
        semaphore = asyncio.Semaphore(VEHICLE_CONCURRENCY)

        async def pull_vehicle(vehicle):
            async with semaphore:
                return await self.pull_vehicle_from_legacy_api(vehicle)

        results = await asyncio.gather(*(pull_vehicle(v) for v in vehicles), return_exceptions=True)

        failures = {}
        for vehicle, result in zip(vehicles, results):
            if isinstance(result, CartrackError):
                failures[vehicle.out_registration] = result
            elif isinstance(result, BaseException):
                raise result
        sent = sum(r for r in results if isinstance(r, int))

        if failures:
            if len(failures) == len(vehicles):
                if all(isinstance(e, CartrackRequestRejected) and e.credentials_rejected for e in failures.values()):
                    # The role may list vehicles but not read their routes: try the Fleet API, as when
                    # the vehicle list itself is refused. Its own count of unreadable points starts afresh.
                    logger.info("Legacy CarTrack API refused the route requests, trying the Fleet API.")
                    self.unreadable_points = 0
                    self.future_points = {}
                    return await self.pull_from_fleet_api()
                # Nothing worked: report it as the run's error.
                raise next(iter(failures.values()))
            await self.warn(
                f"Could not fetch positions for {len(failures)} of {len(vehicles)} vehicles",
                {"failures": {reg: str(e) or type(e).__name__ for reg, e in list(failures.items())[:20]}},
            )
        return {"api": "legacy", "vehicles": len(vehicles), "observations_extracted": sent,
                "vehicles_failed": len(failures)}

    async def new_route_items(self, registration: str, cursor: Optional[datetime], start_at: datetime,
                              end_at: datetime) -> Tuple[List[RouteItem], int]:
        """A vehicle's route points in a window that are newer than its cursor, oldest first, each
        position once; and how many points in the window could not be read."""
        route_items = await _call_with_retries(
            client.get_simple_route, self.base_url, self.username, self.password,
            registration=registration, start_at=start_at, end_at=end_at)
        # The window start is inclusive, so skip the position the cursor already points at.
        new_items = [i for i in route_items if (cursor is None or i.o_event_ts > cursor) and self.believable(i)]
        return _unique_positions(new_items), route_items.unreadable

    async def pull_vehicle_from_legacy_api(self, vehicle: client.VehicleDetails) -> int:
        registration = vehicle.out_registration
        cursor = await self.load_cursor(registration)
        progress = await self.load_read_progress(registration)
        window_start = max(cursor or self.lookback_limit, self.lookback_limit)
        if progress.checked_through is not None:
            # A vehicle whose fixes are not positions never moves its cursor: carry on near where its
            # last read stopped rather than re-read the whole lookback each run (see REREAD_ALLOWANCE).
            allowance = REREAD_ALLOWANCE if progress.caught_up else timedelta(0)
            window_start = max(window_start, progress.checked_through - allowance)
        # The vehicle list gives each vehicle's latest fix. When it shows nothing newer than the
        # cursor, only the latest window is checked, so a parked vehicle costs one route request per
        # run rather than its whole lookback. Should that window hold anything new after all (the list
        # lags behind the route data), the span before it is fetched too, so nothing there is skipped,
        # and the window's own points are sent after it rather than requested again. They were read
        # before that span, so a point CarTrack takes in meanwhile, dated before the newest of them,
        # is lost: the same limit as for any point it takes in late, here widened by the catch-up.
        # A fix without an offset cannot be compared, so the whole span is fetched.
        latest_fix = vehicle.out_event_ts
        latest_window_start = self.end_at - LEGACY_API_WINDOW
        latest_items = None
        span_end = self.end_at
        if latest_fix is not None and latest_fix.tzinfo and latest_fix <= window_start < latest_window_start:
            latest_items, unreadable = await self.new_route_items(registration, cursor, latest_window_start,
                                                                  self.end_at)
            self.unreadable_points += unreadable
            if not latest_items:
                return 0
            span_end = latest_window_start
        progress = await self.start_reread(registration, progress, window_start)
        sent = 0
        while window_start < span_end:
            window_end = min(window_start + LEGACY_API_WINDOW, span_end)
            new_items, unreadable = await self.new_route_items(registration, cursor, window_start, window_end)
            self.unreadable_points += unreadable
            sent += await self.send(registration, vehicle.out_vehicle_id, new_items)
            if new_items:
                cursor = new_items[-1].o_event_ts
            # Saved per window, so a run the runner cancels part-way still moves the vehicle on.
            progress = await self.save_read_progress(registration, progress, window_end, None)
            window_start = window_end
        if latest_items is not None:
            # Both windows hold their shared bound: skip what the loop has just sent.
            latest_items = [i for i in latest_items if cursor is None or i.o_event_ts > cursor]
            sent += await self.send(registration, vehicle.out_vehicle_id, latest_items)
            await self.save_read_progress(registration, progress, self.end_at, None)
        return sent

    # Fleet API: one vehicles/status call, then vehicles/events for all vehicles at once.

    async def pull_from_fleet_api(self) -> dict:
        statuses = await _call_with_retries(client.get_fleet_vehicle_status, self.base_url, self.username,
                                            self.password)
        if statuses.unreadable:
            await self.warn(f"{statuses.unreadable} records in the CarTrack vehicle status have no usable "
                            "registration and were skipped")
        vehicles = {s.registration: s for s in await self.unique_by_registration(statuses, lambda s: s.registration)}
        # CarTrack only tells us the account's time zone through the offset on its timestamps.
        fixes = {reg: s.event_ts for reg, s in vehicles.items() if s.event_ts and s.event_ts.tzinfo}
        if vehicles and not fixes:
            # Without a fix carrying an offset the window cannot be put in the account's time zone, so
            # nothing can be requested. Say why, rather than report a quiet run with no positions every time.
            if any(s.event_ts for s in vehicles.values()):
                reason = "carry no time zone offset"
            elif statuses.unreadable_times:
                reason = "could not be read; CarTrack may have changed its response format"
            else:
                reason = "are missing"
            await self.warn(f"The times of the latest positions in CarTrack's vehicle status {reason}, so no "
                            "positions could be requested from the Fleet API")
        cursors: Dict[str, Optional[datetime]] = {reg: await self.load_cursor(reg) for reg in vehicles}
        progress = {reg: await self.load_read_progress(reg) for reg in vehicles}

        def cursor_floor(registration):
            return max(cursors[registration] or self.lookback_limit, self.lookback_limit)

        def floor(registration):
            read_to, _, caught_up = progress[registration]
            if read_to is None:
                return cursor_floor(registration)
            if registration in fixes and caught_up:
                # From the cursor, so a position CarTrack took in late is still found, but within the
                # allowance before the last read rather than as far back as the lookback.
                return max(cursor_floor(registration), read_to - REREAD_ALLOWANCE)
            # Without a fix nothing says the vehicle has anything new; and a vehicle still catching up
            # must move on, or a catch-up that reads no more than the allowance per run never ends:
            # carry on where the last read stopped.
            return max(cursor_floor(registration), read_to)

        def is_behind(registration):
            if registration not in fixes:
                return True
            # A newer fix than the cursor, and not the one the vehicle had when it was last read: a fix
            # that is not a position (e.g. an ignition change) never moves the cursor, so it would
            # otherwise count as new on every run. A position taken in late changes the fix. Any change
            # counts, not only a later fix, so a fix CarTrack corrects backwards is still read.
            fix_at, fix_read = fixes[registration], progress[registration].fix
            return fix_at > cursor_floor(registration) and (fix_read is None or fix_at != fix_read)

        # Cursors are per vehicle, so start from the vehicle that is furthest behind among those
        # with a fix we have not seen yet. A vehicle that is up to date must not hide another's data.
        # A vehicle whose status gives no usable fix cannot say whether it has anything new, so it
        # counts as outstanding: otherwise no run would ever start early enough to cover it.
        behind = [reg for reg in vehicles if is_behind(reg)]
        outstanding = [floor(reg) for reg in behind]
        result = {"api": "fleet", "vehicles": len(vehicles), "observations_extracted": 0}
        if not outstanding or not fixes:
            # Without any fix carrying an offset the account's time zone is unknown (see the warning above).
            return result

        # Use the newest fix: an old one may carry the other side of a daylight-saving change.
        # Known limit, as in the Gundi v1 connector: one offset serves the whole run, so windows of a
        # catch-up that crosses a daylight-saving change are an hour off on the far side of it.
        account_tz = timezone(max(fixes.values()).utcoffset())
        window_start = min(outstanding)
        # Events come for every vehicle at once, but only vehicles whose cursor (or lookback) is at or
        # after the run's start have their whole span in this run's windows. Taking another vehicle's
        # events would move its cursor past the span before the run's start, which is never requested.
        # Such a vehicle is pulled on a run that starts early enough: once its own status shows a fix
        # newer than its cursor, or another vehicle starts the run there.
        covered = {registration for registration in vehicles if floor(registration) >= window_start}
        # The vehicles that start runs: once a window is read, it need not be read again for them.
        covered_behind = [registration for registration in behind if registration in covered]
        for registration in covered_behind:
            progress[registration] = await self.start_reread(registration, progress[registration],
                                                             floor(registration))
        while window_start < self.end_at:
            window_end = min(window_start + FLEET_API_WINDOW, self.end_at)

            # Read every page before using any of it: page order is not documented, and the
            # cursors must only move forward once the whole window is in hand.
            route_items: Dict[str, List[RouteItem]] = {}
            page_digests = set()
            page = 1
            while True:
                events = await _call_with_retries(
                    client.get_fleet_events_page, self.base_url, self.username, self.password,
                    attempts=FLEET_EVENTS_RETRY_ATTEMPTS, request_timeout=client.FLEET_EVENTS_TIMEOUT,
                    start_at=window_start, end_at=window_end, account_tz=account_tz,
                    page=page, limit=FLEET_API_PAGE_SIZE)
                if not events.counted:
                    if events.digest in page_digests:
                        break  # the same page again: the endpoint ignores `page`, and this was all
                    page_digests.add(events.digest)
                self.unreadable_points += events.unreadable
                for item in events.items:
                    registration = item.o_registration
                    if registration in covered and (cursors[registration] is None
                                                    or item.o_event_ts > cursors[registration]) \
                            and self.believable(item):
                        route_items.setdefault(registration, []).append(item)
                if page >= events.last_page:
                    break
                if not events.counted and page >= MAX_UNCOUNTED_EVENT_PAGES:
                    # Sent rather than failed: failing would hit this window on every run, and stall
                    # the pull here for good. Reported once, at the end of the run.
                    self.capped_windows.append((window_start, window_end))
                    break
                page += 1

            for registration, items in route_items.items():
                # Pages read while CarTrack takes in new events can repeat one: send each position once.
                items = _unique_positions(items)
                result["observations_extracted"] += await self.send(
                    registration, vehicles[registration].vehicle_id, items)
                cursors[registration] = items[-1].o_event_ts
            # Saved per window, so a run the runner cancels part-way still moves these vehicles on.
            for registration in covered_behind:
                # The fix counts as read once the cursor has reached it, or once a window passed it
                # FIX_EVENT_GRACE ago (a fix that is not a position never moves the cursor, but its event
                # may also just not be readable yet); until then keep the one read before, so the vehicle
                # is read again. The run stops short of now and may be cancelled part-way, so a fix a
                # little ahead of now (CarTrack's clock running fast) is reached by a later run. One too
                # far ahead to be believed no window will reach soon: it counts once the last window is
                # read, rather than keep every run reading this vehicle again until then.
                fix, cursor = fixes.get(registration), cursors[registration]
                reached = fix is not None and ((cursor is not None and cursor >= fix)
                                               or fix <= window_end - FIX_EVENT_GRACE
                                               or (window_end >= self.end_at and fix > self.latest_believable))
                progress[registration] = await self.save_read_progress(
                    registration, progress[registration], window_end, fix if reached else None)

            window_start = window_end
        return result


def _read_time(state: dict, key: str) -> Optional[datetime]:
    try:
        value = datetime.fromisoformat(state[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _unique_positions(items: List[RouteItem]) -> List[RouteItem]:
    """The items oldest first, with each position (time and place) once."""
    return sorted({(i.o_event_ts, i.o_latitude, i.o_longitude): i for i in items}.values(),
                  key=lambda i: i.o_event_ts)


def _to_observation(*, registration: str, vehicle_id: Optional[str], route_item: RouteItem,
                    subject_type: Optional[str] = None) -> dict:
    # `source` and the `additional` keys match what the Gundi v1 connector sent, so
    # migrated integrations keep feeding the same sources and subjects.
    observation = {
        "source": registration,
        "source_name": route_item.o_registration,
        "type": "tracking-device",
        "recorded_at": route_item.o_event_ts.isoformat(),
        "location": {"lat": route_item.o_latitude, "lon": route_item.o_longitude},
        "additional": {
            "o_event_location": route_item.o_event_location,
            "o_ignition": route_item.o_ignition,
            "o_odometer": route_item.o_odometer,
            "o_speed": route_item.o_speed,
            "o_device_id": vehicle_id,
        },
    }
    if subject_type:
        # Sent only when set: ER keeps its default type for new subjects otherwise.
        observation["subject_type"] = subject_type
    return observation
