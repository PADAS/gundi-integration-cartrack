import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import httpx
import stamina
from gundi_core.events import LogLevel
from gundi_core.schemas.v2 import Integration

from app.services.action_scheduler import crontab_schedule
from app.services.activity_logger import activity_logger, log_action_activity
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
from app.services.utils import find_config_for_action, generate_batches
from . import client
from .client import CartrackBadResponse, CartrackError, CartrackRequestRejected, RouteItem
from .configurations import AuthenticateConfig, PullObservationsConfig
from .core import action_title

logger = logging.getLogger(__name__)

state_manager = IntegrationStateManager()

PULL_OBSERVATIONS_ACTION_ID = "pull_observations"

# CarTrack failures worth retrying within a run: it did not answer.
TRANSPORT_ERRORS = (httpx.TimeoutException, httpx.ConnectError)
RETRY_POLICY = dict(on=TRANSPORT_ERRORS, attempts=4, timeout=30, wait_initial=1.0, wait_max=10.0)

# Window per get_simple_route request.
LEGACY_API_WINDOW = timedelta(minutes=60)
# Kept small on purpose: large event responses from CarTrack arrive slowly or fail with HTTP 500.
FLEET_API_WINDOW = timedelta(minutes=15)
FLEET_API_PAGE_SIZE = 200
# Vehicles whose routes are fetched at once on the legacy API.
VEHICLE_CONCURRENCY = 10
OBSERVATIONS_BATCH_SIZE = 200


async def _call_with_retries(func, *args, **kwargs):
    async for attempt in stamina.retry_context(**RETRY_POLICY):
        with attempt:
            return await func(*args, **kwargs)


def _as_integration_error(error: Exception) -> IntegrationError:
    if isinstance(error, CartrackRequestRejected):
        if error.credentials_rejected:
            return IntegrationAuthError(str(error), status_code=error.status_code)
        if error.status_code == 429:
            return IntegrationRateLimitError(str(error), status_code=error.status_code)
        return IntegrationBadResponseError(str(error), status_code=error.status_code)
    if isinstance(error, CartrackBadResponse):
        return IntegrationBadResponseError(str(error))
    if isinstance(error, TRANSPORT_ERRORS):
        return IntegrationConnectionError(f"Could not reach CarTrack: {type(error).__name__}")
    return IntegrationError(str(error))


def _get_credentials(integration: Integration, auth_config: Optional[AuthenticateConfig] = None) -> Tuple[str, str, str]:
    """The CarTrack API root, login and password for an integration."""
    if auth_config is None:
        stored = find_config_for_action(configurations=integration.configurations, action_id="auth")
        if not stored:
            raise IntegrationConfigurationError(
                "The integration has no CarTrack credentials: set the login and password in its Authentication settings.")
        auth_config = AuthenticateConfig.parse_obj(stored.data)
    base_url = (integration.base_url or "").strip()
    if not base_url:
        raise IntegrationConfigurationError(
            "The integration has no CarTrack API URL: set its base URL (e.g. https://fleetapi-za.cartrack.com/rest).")
    return base_url, auth_config.username, auth_config.password.get_secret_value()


@action_title("Authentication")
async def action_auth(integration: Integration, action_config: AuthenticateConfig):
    try:
        base_url, username, password = _get_credentials(integration, auth_config=action_config)
    except IntegrationConfigurationError as e:
        return {"valid_credentials": False, "error": e.message}
    try:
        api, vehicle_count = await _call_with_retries(client.check_credentials, base_url, username, password)
    except CartrackRequestRejected as e:
        if e.credentials_rejected:
            return {"valid_credentials": False, "error": str(e)}
        raise _as_integration_error(e) from e
    except (CartrackError, *TRANSPORT_ERRORS) as e:
        raise _as_integration_error(e) from e
    return {"valid_credentials": True, "api": api, "vehicle_count": vehicle_count}


@crontab_schedule("*/5 * * * *")
@activity_logger()
async def action_pull_observations(integration: Integration, action_config: PullObservationsConfig):
    base_url, username, password = _get_credentials(integration)
    end_at = datetime.now(tz=timezone.utc)
    puller = _ObservationsPuller(integration_id=str(integration.id), base_url=base_url, username=username,
                                 password=password, end_at=end_at,
                                 lookback_limit=end_at - timedelta(minutes=action_config.lookback_minutes))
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
    except (CartrackError, *TRANSPORT_ERRORS) as e:
        raise _as_integration_error(e) from e


class _ObservationsPuller:
    """One run of pull_observations for one integration."""

    def __init__(self, *, integration_id: str, base_url: str, username: str, password: str,
                 end_at: datetime, lookback_limit: datetime):
        self.integration_id = integration_id
        self.base_url = base_url
        self.username = username
        self.password = password
        self.end_at = end_at
        self.lookback_limit = lookback_limit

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

    async def send(self, registration: str, vehicle_id: str, route_items: List[RouteItem]) -> int:
        """Send a vehicle's positions to Gundi, then move its cursor to the newest one."""
        if not route_items:
            return 0
        observations = [_to_observation(registration=registration, vehicle_id=vehicle_id, route_item=item)
                        for item in route_items]
        for batch in generate_batches(observations, OBSERVATIONS_BATCH_SIZE):
            await send_observations_to_gundi(observations=batch, integration_id=self.integration_id)
        await self.save_cursor(registration, max(item.o_event_ts for item in route_items))
        return len(observations)

    # Legacy API: one get_simple_route call per vehicle and window.

    async def pull_from_legacy_api(self, vehicles: List[client.VehicleDetails]) -> dict:
        semaphore = asyncio.Semaphore(VEHICLE_CONCURRENCY)

        async def pull_vehicle(vehicle):
            async with semaphore:
                return await self.pull_vehicle_from_legacy_api(vehicle)

        results = await asyncio.gather(*(pull_vehicle(v) for v in vehicles), return_exceptions=True)

        failures = {}
        for vehicle, result in zip(vehicles, results):
            if isinstance(result, (CartrackError, *TRANSPORT_ERRORS)):
                failures[vehicle.out_registration] = result
            elif isinstance(result, BaseException):
                raise result
        sent = sum(r for r in results if isinstance(r, int))

        if failures:
            if len(failures) == len(vehicles):
                # Nothing worked: report it as the run's error.
                raise next(iter(failures.values()))
            await log_action_activity(
                integration_id=self.integration_id,
                action_id=PULL_OBSERVATIONS_ACTION_ID,
                level=LogLevel.WARNING,
                title=f"Could not fetch positions for {len(failures)} of {len(vehicles)} vehicles",
                data={"failures": {reg: str(e) or type(e).__name__ for reg, e in list(failures.items())[:20]}},
            )
        return {"api": "legacy", "vehicles": len(vehicles), "observations_extracted": sent,
                "vehicles_failed": len(failures)}

    async def pull_vehicle_from_legacy_api(self, vehicle: client.VehicleDetails) -> int:
        registration = vehicle.out_registration
        cursor = await self.load_cursor(registration)
        window_start = max(cursor or self.lookback_limit, self.lookback_limit)
        sent = 0
        while window_start < self.end_at:
            window_end = min(window_start + LEGACY_API_WINDOW, self.end_at)
            route_items = await _call_with_retries(
                client.get_simple_route, self.base_url, self.username, self.password,
                registration=registration, start_at=window_start, end_at=window_end)
            # The window start is inclusive, so skip the position the cursor already points at.
            new_items = sorted((i for i in route_items if cursor is None or i.o_event_ts > cursor),
                               key=lambda i: i.o_event_ts)
            sent += await self.send(registration, vehicle.out_vehicle_id, new_items)
            if new_items:
                cursor = new_items[-1].o_event_ts
            window_start = window_end
        return sent

    # Fleet API: one vehicles/status call, then vehicles/events for all vehicles at once.

    async def pull_from_fleet_api(self) -> dict:
        statuses = await _call_with_retries(client.get_fleet_vehicle_status, self.base_url, self.username,
                                            self.password)
        vehicles = {s.registration: s for s in statuses}
        # CarTrack only tells us the account's time zone through the offset on its timestamps.
        fixes = {s.registration: s.event_ts for s in statuses if s.event_ts and s.event_ts.tzinfo}
        cursors: Dict[str, Optional[datetime]] = {reg: await self.load_cursor(reg) for reg in vehicles}

        def floor(registration):
            return max(cursors[registration] or self.lookback_limit, self.lookback_limit)

        # Cursors are per vehicle, so start from the vehicle that is furthest behind among those
        # with a fix we have not seen yet. A vehicle that is up to date must not hide another's data.
        outstanding = [floor(reg) for reg, fix_at in fixes.items() if fix_at > floor(reg)]
        result = {"api": "fleet", "vehicles": len(vehicles), "observations_extracted": 0}
        if not outstanding:
            return result

        # Use the newest fix: an old one may carry the other side of a daylight-saving change.
        account_tz = timezone(max(fixes.values()).utcoffset())
        window_start = min(outstanding)
        while window_start < self.end_at:
            window_end = min(window_start + FLEET_API_WINDOW, self.end_at)

            # Read every page before using any of it: page order is not documented, and the
            # cursors must only move forward once the whole window is in hand.
            route_items: Dict[str, List[RouteItem]] = {}
            page = 1
            while True:
                events = await _call_with_retries(
                    client.get_fleet_events_page, self.base_url, self.username, self.password,
                    start_at=window_start, end_at=window_end, account_tz=account_tz,
                    page=page, limit=FLEET_API_PAGE_SIZE)
                for item in events.items:
                    registration = item.o_registration
                    if registration in vehicles and (cursors[registration] is None
                                                     or item.o_event_ts > cursors[registration]):
                        route_items.setdefault(registration, []).append(item)
                if page >= events.last_page:
                    break
                page += 1

            for registration, items in route_items.items():
                items.sort(key=lambda i: i.o_event_ts)
                result["observations_extracted"] += await self.send(
                    registration, vehicles[registration].vehicle_id, items)
                cursors[registration] = items[-1].o_event_ts

            window_start = window_end
        return result


def _to_observation(*, registration: str, vehicle_id: str, route_item: RouteItem) -> dict:
    # `source` and the `additional` keys match what the Gundi v1 connector sent, so
    # migrated integrations keep feeding the same sources and subjects.
    return {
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
