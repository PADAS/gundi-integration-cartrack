"""Client for the CarTrack APIs.

CarTrack serves two APIs from the same root URL (for example
https://fleetapi-za.cartrack.com/rest), both with HTTP Basic auth:

- the legacy API: `get_vehicle_list_all_details` and `get_simple_route`;
- the Fleet API: `vehicles/status` and `vehicles/events`.

Some accounts (or API keys) may only use one of them, so callers try the
legacy API first and fall back to the Fleet API on a 401/403.

This module is independent of Gundi: functions take plain values, return
plain models, and raise the exceptions below (or httpx transport errors when
CarTrack cannot be reached). Retries are the caller's concern.
"""
import logging
from datetime import datetime, timezone, tzinfo
from typing import Any, List, Optional, Tuple

import httpx
import pydantic

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = httpx.Timeout(20.0, connect=3.1)
# Event pages can be slow to build on CarTrack's side.
FLEET_EVENTS_TIMEOUT = httpx.Timeout(60.0, connect=3.1)

# The Fleet API reads start_timestamp/end_timestamp as wall-clock time in the account's time zone.
FLEET_API_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
# The legacy route endpoint reports ignition as "2" (on) or "1" (off); the Fleet API uses booleans.
LEGACY_IGNITION_CODES = {True: "2", False: "1"}

# Statuses that mean "these credentials may not use this endpoint", as opposed to a server fault.
CREDENTIALS_REJECTED = (401, 403)


class CartrackError(Exception):
    """Base class for CarTrack client errors."""


class CartrackRequestRejected(CartrackError):
    """CarTrack answered a request with a non-200 status."""

    def __init__(self, *, status_code: int, detail: str, what: str):
        self.status_code = status_code
        self.detail = detail
        self.what = what
        message = f"CarTrack rejected the {what} request: HTTP {status_code}"
        if detail:
            message += f" ({detail})"
        if self.credentials_rejected:
            message += (". Check that the login and password/API key are current and that the account"
                        " is permitted to use the CarTrack API.")
        super().__init__(message)

    @property
    def credentials_rejected(self) -> bool:
        return self.status_code in CREDENTIALS_REJECTED


class CartrackBadResponse(CartrackError):
    """CarTrack answered 200 with a body we cannot read."""

    def __init__(self, *, what: str, reason: str = ""):
        self.what = what
        super().__init__(f"CarTrack returned an unreadable {what} response" + (f": {reason}" if reason else ""))


class VehicleDetails(pydantic.BaseModel):
    # Only the registration is required: it is the observations' source.
    out_vehicle_id: Optional[str]
    out_registration: str
    out_event_ts: Optional[datetime]
    out_latitude: Optional[float]
    out_longitude: Optional[float]
    out_bearing: Optional[str]
    out_speed: Optional[str]
    out_event_description: Optional[str]
    out_event_odo: Optional[str]
    out_ignition: Optional[str]
    out_current_geofence: Optional[str]

    @pydantic.validator("*", pre=True)
    def blank_is_unset(cls, value):
        # CarTrack sends "" for details a vehicle does not have yet (e.g. no fix): read it as unset,
        # rather than fail the vehicle for a field the pull does not need.
        return None if isinstance(value, str) and not value.strip() else value


class RouteItem(pydantic.BaseModel):
    """One track point, in the legacy `get_simple_route` shape.

    Fleet API events are expressed in this shape too, so both APIs produce
    identical observations.
    """
    o_registration: str
    o_event_ts: datetime
    o_event_location: Optional[str]
    o_latitude: float
    o_longitude: float
    o_ignition: Optional[str]
    o_odometer: Optional[str]
    o_speed: Optional[str]

    @pydantic.validator("o_event_ts")
    def assume_utc_when_naive(cls, value: datetime) -> datetime:
        # CarTrack sends an offset (e.g. "2026-12-01 17:27:37+02"). Should one ever be missing,
        # read it as UTC rather than leave a naive time that cannot be compared with cursors.
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


class FleetVehicleStatus(pydantic.BaseModel):
    registration: str
    vehicle_id: Optional[str]
    # The time of the vehicle's latest fix, with CarTrack's offset (the account's time zone).
    event_ts: Optional[datetime]


class FleetEventsPage(pydantic.BaseModel):
    items: List[RouteItem]
    last_page: int = 1


def describe_error_response(response: httpx.Response) -> str:
    """Pull CarTrack's own explanation out of an error response, if it gave one."""
    try:
        error = response.json().get("error") or {}
        nested = error.get("data") or {}
        return str(nested.get("message") or error.get("message") or "")[:300]
    except Exception:
        return ""


async def _get(base_url: str, path: str, *, username: str, password: str, what: str,
               params: dict = None, timeout: httpx.Timeout = DEFAULT_TIMEOUT):
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.get(f"{base_url.rstrip('/')}/{path}", params=params,
                                    auth=httpx.BasicAuth(username, password))
    if response.status_code != 200:
        raise CartrackRequestRejected(status_code=response.status_code,
                                      detail=describe_error_response(response), what=what)
    try:
        return response.json()
    except ValueError as e:
        raise CartrackBadResponse(what=what, reason="not JSON") from e


def _expect(body: Any, kind: type, what: str):
    """The body if it has the expected JSON type.

    null, [] and {} read as empty (the Gundi v1 connector read any empty body as "nothing"), but other
    values of the wrong type, false, 0 and "" included, are unreadable.
    """
    if body is None or (isinstance(body, (list, dict)) and not body):
        return kind()
    if not isinstance(body, kind):
        raise CartrackBadResponse(what=what, reason=f"expected a JSON {'list' if kind is list else 'object'}")
    return body


# Legacy API

async def get_vehicle_list(base_url: str, username: str, password: str) -> List[VehicleDetails]:
    """Details for every vehicle the credentials can see."""
    body = _expect(await _get(base_url, "get_vehicle_list_all_details", username=username, password=password,
                              what="vehicle list"), list, "vehicle list")
    # One vehicle at a time: one unreadable record must not stop the pull for every other vehicle.
    vehicles = []
    for item in body:
        try:
            vehicles.append(VehicleDetails.parse_obj(item))
        except pydantic.ValidationError:
            continue
    if body and not vehicles:
        raise CartrackBadResponse(what="vehicle list", reason="no vehicle record could be read")
    if len(vehicles) < len(body):
        logger.warning("Skipped %s of %s unreadable records in the CarTrack vehicle list.",
                       len(body) - len(vehicles), len(body))
    return vehicles


async def get_simple_route(base_url: str, username: str, password: str, *, registration: str,
                           start_at: datetime, end_at: datetime) -> List[RouteItem]:
    """A vehicle's track points between two times. Unusable points are skipped."""
    # ISO 8601 with the offset, as the Gundi v1 connector sent them.
    body = await _get(base_url, "get_simple_route", username=username, password=password,
                      what="vehicle route",
                      params={"start_ts": start_at.isoformat(), "end_ts": end_at.isoformat(), "reg": registration})
    items = []
    for item in _expect(body, list, "vehicle route"):
        try:
            items.append(RouteItem.parse_obj(item))
        except pydantic.ValidationError:
            continue
    return items


# Fleet API

async def get_fleet_vehicle_status(base_url: str, username: str, password: str) -> List[FleetVehicleStatus]:
    """Every vehicle with its latest fix time, from the Fleet API."""
    body = await _get(base_url, "vehicles/status", username=username, password=password,
                      what="vehicle status")
    vehicles = []
    for item in _expect(_expect(body, dict, "vehicle status").get("data"), list, "vehicle status"):
        if not isinstance(item, dict):
            continue
        registration = item.get("registration")
        if not registration:
            continue
        try:
            event_ts = pydantic.parse_obj_as(Optional[datetime], item.get("event_ts"))
        except pydantic.ValidationError:
            event_ts = None
        vehicle_id = item.get("vehicle_id")
        vehicles.append(FleetVehicleStatus(registration=registration,
                                           vehicle_id=None if vehicle_id is None else str(vehicle_id),
                                           event_ts=event_ts))
    return vehicles


def parse_fleet_event(item: dict) -> Optional[RouteItem]:
    """Express a Fleet API event as a route item, or None if it has no usable position."""
    if not isinstance(item, dict):
        return None
    try:
        return RouteItem(o_registration=item.get("registration"),
                         o_event_ts=item.get("event_ts"),
                         o_event_location=item.get("position_description"),
                         o_latitude=item.get("latitude"),
                         o_longitude=item.get("longitude"),
                         o_ignition=LEGACY_IGNITION_CODES.get(item.get("ignition")),
                         o_odometer=item.get("odometer"),
                         o_speed=item.get("speed"))
    except pydantic.ValidationError:
        return None


def to_account_wall_clock(moment: datetime, account_tz: tzinfo) -> str:
    # Convert, rather than add the offset: a timestamp from CarTrack already carries its offset.
    return moment.astimezone(account_tz).strftime(FLEET_API_TIMESTAMP_FORMAT)


async def get_fleet_events_page(base_url: str, username: str, password: str, *, start_at: datetime,
                                end_at: datetime, account_tz: tzinfo, page: int = 1,
                                limit: int = 200) -> FleetEventsPage:
    """One page of events for all vehicles between two times, from the Fleet API.

    `account_tz` is the account's time zone: CarTrack reads the window as
    wall-clock time there. Events without a usable position are skipped.
    """
    body = await _get(base_url, "vehicles/events", username=username, password=password,
                      what="vehicle events", timeout=FLEET_EVENTS_TIMEOUT,
                      params={"start_timestamp": to_account_wall_clock(start_at, account_tz),
                              "end_timestamp": to_account_wall_clock(end_at, account_tz),
                              "limit": limit,
                              "page": page})
    body = _expect(body, dict, "vehicle events")
    items = [route_item for route_item in map(parse_fleet_event, _expect(body.get("data"), list, "vehicle events"))
             if route_item]
    meta = body.get("meta")
    try:
        last_page = int((meta.get("last_page") if isinstance(meta, dict) else None) or 1)
    except (TypeError, ValueError):
        raise CartrackBadResponse(what="vehicle events", reason="unreadable last_page") from None
    return FleetEventsPage(items=items, last_page=last_page)


async def check_credentials(base_url: str, username: str, password: str) -> Tuple[str, int]:
    """Which API the credentials may use, and how many vehicles they see there.

    Returns ("legacy", n) or ("fleet", n). Raises CartrackRequestRejected if
    neither API accepts them.
    """
    try:
        return "legacy", len(await get_vehicle_list(base_url, username, password))
    except CartrackRequestRejected as e:
        if not e.credentials_rejected:
            raise
    return "fleet", len(await get_fleet_vehicle_status(base_url, username, password))
