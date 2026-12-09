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
import hashlib
import json
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, List, Optional, Tuple

import httpx
import pydantic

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

    @pydantic.validator("o_latitude")
    def latitude_in_range(cls, value: float) -> float:
        # Gundi rejects the whole batch for one point out of range, which would hold the cursor back.
        if not -90 <= value <= 90:
            raise ValueError("latitude out of range")
        return value

    @pydantic.validator("o_longitude")
    def longitude_in_range(cls, value: float) -> float:
        if not -180 <= value <= 180:
            raise ValueError("longitude out of range")
        return value

    @pydantic.root_validator(skip_on_failure=True)
    def not_null_island(cls, values: dict) -> dict:
        # Read as no position (see _has_position), so such a point is skipped rather than sent.
        if _is_null_island(values.get("o_latitude"), values.get("o_longitude")):
            raise ValueError("no position (0, 0)")
        return values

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


class Parsed(list):
    """Records read from a CarTrack response, and how many records in it could not be read.

    Records that are expected to be skipped (an event without a position) are not counted.
    """

    def __init__(self, items=(), unreadable: int = 0, unreadable_times: int = 0):
        super().__init__(items)
        self.unreadable = unreadable
        # Records kept, but with a time that could not be read (Fleet vehicle statuses).
        self.unreadable_times = unreadable_times


class FleetEventsPage(pydantic.BaseModel):
    items: List[RouteItem]
    last_page: int = 1
    # Whether CarTrack gave the page count. Without it, last_page is a guess: the next page, until
    # one comes back empty.
    counted: bool = True
    # Without a page count, a fingerprint of the page's records: an endpoint that ignores `page` sends
    # the same page every time, and the caller stops when one repeats.
    digest: str = ""
    # Events with a position that could not be read (events without one are expected and not counted).
    unreadable: int = 0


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
    if not 200 <= response.status_code < 300:
        raise CartrackRequestRejected(status_code=response.status_code,
                                      detail=describe_error_response(response), what=what)
    if not response.content.strip():
        return None  # e.g. 204 No Content: nothing to report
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


def _fleet_data(body: Any, what: str, *, empty_means_none: bool) -> list:
    """The `data` list of a Fleet API response.

    An error envelope is unreadable even with HTTP 200. Where `empty_means_none` is not set (the
    vehicle status), an envelope without `data` is unreadable too: reading it as an empty fleet would
    report success, and valid credentials, while nothing can be pulled. Where it is set (a window of
    events), an empty response or `"data": null` means no events, as the Gundi v1 connector read it;
    an envelope without `data` at all is still unreadable, so a changed envelope is not taken for an
    empty window and moved past.
    """
    if body is None:
        if empty_means_none:
            return []
        raise CartrackBadResponse(what=what, reason="empty response")
    if not isinstance(body, dict):
        raise CartrackBadResponse(what=what, reason="expected a JSON object")
    error = body.get("error")
    if error:
        message = (error.get("message") if isinstance(error, dict) else error) or "an error"
        raise CartrackBadResponse(what=what, reason=f"CarTrack reported {str(message)[:300]}")
    data = body.get("data")
    if data is None:
        if empty_means_none and "data" in body:
            return []
        raise CartrackBadResponse(what=what, reason="no data")
    if not isinstance(data, list):
        raise CartrackBadResponse(what=what, reason="expected a JSON list of data")
    return data


def _has_position(item: dict, latitude: str, longitude: str) -> bool:
    values = [item.get(key) for key in (latitude, longitude)]
    if any(value in (None, "") for value in values):
        return False
    return not _is_null_island(*values)


def _is_null_island(latitude: Any, longitude: Any) -> bool:
    """Whether a position is exactly 0, 0: what trackers commonly report without a GPS fix."""
    try:
        return float(latitude) == 0 and float(longitude) == 0
    except (TypeError, ValueError):
        return False


# Legacy API

def parse_vehicle(item: Any) -> Optional[VehicleDetails]:
    """A vehicle-list record, or None if it has no usable registration.

    Only the registration is needed to pull a vehicle, so a detail that cannot be read (e.g.
    out_latitude "N/A", out_event_ts "0000-00-00 00:00:00") is dropped rather than the vehicle.
    """
    if not isinstance(item, dict):
        return None
    try:
        return VehicleDetails.parse_obj(item)
    except pydantic.ValidationError as e:
        unreadable = {error["loc"][0] for error in e.errors() if error["loc"]}
        if "out_registration" in unreadable:
            return None
    try:
        return VehicleDetails.parse_obj({**item, **{field: None for field in unreadable}})
    except pydantic.ValidationError:
        return None


async def get_vehicle_list(base_url: str, username: str, password: str) -> Parsed:
    """Details for every vehicle the credentials can see; `unreadable` counts records without a registration."""
    body = await _get(base_url, "get_vehicle_list_all_details", username=username, password=password,
                      what="vehicle list")
    if body is None:
        # Not read as "no vehicles", which would report valid credentials and pull nothing. Nor is it
        # a reason to try the Fleet API: credentials the legacy API refuses get a 401/403 (as in the
        # Gundi v1 connector), so an empty answer is unexplained and the run fails saying so.
        raise CartrackBadResponse(what="vehicle list", reason="empty response")
    body = _expect(body, list, "vehicle list")
    # One vehicle at a time: one unreadable record must not stop the pull for every other vehicle.
    vehicles = [vehicle for vehicle in map(parse_vehicle, body) if vehicle]
    if body and not vehicles:
        raise CartrackBadResponse(what="vehicle list", reason="no vehicle record could be read")
    return Parsed(vehicles, unreadable=len(body) - len(vehicles))


async def get_simple_route(base_url: str, username: str, password: str, *, registration: str,
                           start_at: datetime, end_at: datetime) -> Parsed:
    """A vehicle's track points between two times.

    Points without a position are skipped; points with one that cannot be read are skipped and
    counted in `unreadable`, so a change in CarTrack's format does not pass for "no data".
    """
    # ISO 8601 with the offset, as the Gundi v1 connector sent them; both in UTC, so the two bounds
    # always carry the same offset whatever time zones the callers' datetimes are in.
    body = await _get(base_url, "get_simple_route", username=username, password=password,
                      what="vehicle route",
                      params={"start_ts": start_at.astimezone(timezone.utc).isoformat(),
                              "end_ts": end_at.astimezone(timezone.utc).isoformat(), "reg": registration})
    items, unreadable = [], 0
    for item in _expect(body, list, "vehicle route"):
        try:
            items.append(RouteItem.parse_obj(item))
        except pydantic.ValidationError:
            if isinstance(item, dict) and not _has_position(item, "o_latitude", "o_longitude"):
                continue
            unreadable += 1
    return Parsed(items, unreadable=unreadable)


# Fleet API

async def get_fleet_vehicle_status(base_url: str, username: str, password: str) -> Parsed:
    """Every vehicle with its latest fix time, from the Fleet API.

    `unreadable` counts records without a usable registration (skipped); `unreadable_times` counts
    vehicles whose fix time was there but could not be read (kept, without a fix time).
    """
    body = await _get(base_url, "vehicles/status", username=username, password=password,
                      what="vehicle status")
    data = _fleet_data(body, "vehicle status", empty_means_none=False)
    vehicles, unreadable_times = [], 0
    for item in data:
        if not isinstance(item, dict) or not item.get("registration"):
            continue
        try:
            event_ts = pydantic.parse_obj_as(Optional[datetime], item.get("event_ts"))
        except pydantic.ValidationError:
            event_ts = None
            unreadable_times += 1
        vehicle_id = item.get("vehicle_id")
        try:
            vehicles.append(FleetVehicleStatus(registration=item["registration"],
                                               vehicle_id=None if vehicle_id is None else str(vehicle_id),
                                               event_ts=event_ts))
        except pydantic.ValidationError:
            continue  # e.g. a registration that is not text: not a vehicle we can name
    return Parsed(vehicles, unreadable=len(data) - len(vehicles), unreadable_times=unreadable_times)


def _ignition_code(ignition: Any) -> Optional[str]:
    # True/False, or 1/0 (read alike by the Gundi v1 connector); anything else, unhashable values
    # included, has no code.
    if isinstance(ignition, (bool, int)) and ignition in (0, 1):
        return LEGACY_IGNITION_CODES[bool(ignition)]
    return None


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
                         o_ignition=_ignition_code(item.get("ignition")),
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
    items, unreadable = [], 0
    data = _fleet_data(body, "vehicle events", empty_means_none=True)
    for item in data:
        route_item = parse_fleet_event(item)
        if route_item:
            items.append(route_item)
        elif not isinstance(item, dict) or _has_position(item, "latitude", "longitude"):
            unreadable += 1  # events without a position (e.g. ignition changes) are expected
    meta = body.get("meta") if isinstance(body, dict) else None
    last_page = meta.get("last_page") if isinstance(meta, dict) else None
    if last_page in (None, "", 0):
        # Without a page count, any page but an empty one may not be the last (CarTrack may serve
        # fewer than `limit` per page): ask for the next one. The caller caps how many it reads.
        digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()
        return FleetEventsPage(items=items, last_page=page + 1 if data else page, counted=False,
                               digest=digest, unreadable=unreadable)
    try:
        last_page = int(last_page)
    except (TypeError, ValueError):
        raise CartrackBadResponse(what="vehicle events", reason="unreadable last_page") from None
    return FleetEventsPage(items=items, last_page=last_page, unreadable=unreadable)


# How many vehicles check_credentials tries the route endpoint with.
ROUTE_CHECK_VEHICLES = 3


async def check_credentials(base_url: str, username: str, password: str) -> Tuple[str, int]:
    """Which API the credentials may use, and how many vehicles they see there.

    Returns ("legacy", n) or ("fleet", n). Raises CartrackRequestRejected if
    neither API accepts them.
    """
    try:
        vehicles = await get_vehicle_list(base_url, username, password)
    except CartrackRequestRejected as e:
        if not e.credentials_rejected:
            raise
        return "fleet", len(await get_fleet_vehicle_status(base_url, username, password))
    if not vehicles:
        return "legacy", 0
    # The pull also needs the route endpoint, which a role may refuse while it allows the list. A few
    # vehicles are tried, as a refusal could be for one vehicle rather than for the endpoint.
    now = datetime.now(timezone.utc)
    refusal = failure = None
    for vehicle in vehicles[:ROUTE_CHECK_VEHICLES]:
        try:
            await get_simple_route(base_url, username, password, registration=vehicle.out_registration,
                                   start_at=now - timedelta(minutes=1), end_at=now)
        except CartrackRequestRejected as e:
            if e.credentials_rejected:
                refusal = refusal or e
            else:
                failure = failure or e
            continue
        except CartrackBadResponse as e:
            failure = failure or e
            continue
        # A readable route shows the legacy API serves these credentials (as the pull would: a
        # vehicle whose route fails is reported on its own, and the others are still pulled).
        return "legacy", len(vehicles)
    if failure:
        # No route tried could be read, and not because of the credentials (e.g. a wrong Connection
        # URL, or CarTrack erring): report it, as the pull would fail the same way.
        raise failure
    # Every route was refused: the pull can only use the Fleet API. Should that refuse them too, the
    # route refusal says more than the Fleet one about why the legacy API cannot be used.
    try:
        return "fleet", len(await get_fleet_vehicle_status(base_url, username, password))
    except CartrackRequestRejected as e:
        if not e.credentials_rejected:
            raise
        raise refusal from e
