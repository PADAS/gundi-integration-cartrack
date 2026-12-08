"""CarTrack pull_observations and auth actions.

Ported from the Gundi v1 connector (cdip-integrations/car_track): the legacy API
is used first, and the Fleet API (/vehicles/status, /vehicles/events) when the
legacy API refuses the credentials with a 401/403.
"""
import re
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import respx
import stamina

from app.actions import handlers
from app.actions.configurations import AuthenticateConfig, PullObservationsConfig
from app.services.errors import (
    IntegrationAuthError,
    IntegrationBadResponseError,
    IntegrationConfigurationError,
    IntegrationConnectionError,
)

API_ROOT = "https://fleetapi-za.cartrack.example/rest"
LEGACY_LIST_URL = f"{API_ROOT}/get_vehicle_list_all_details"
LEGACY_ROUTE_URL = f"{API_ROOT}/get_simple_route"
STATUS_URL = f"{API_ROOT}/vehicles/status"
EVENTS_URL = f"{API_ROOT}/vehicles/events"

SAST = timezone(timedelta(hours=2))
FLEET_API_FMT = "%Y-%m-%d %H:%M:%S"
ROLE_REJECTION = httpx.Response(
    403, json={"data": None, "error": {"code": 403, "message": "Unauthorized",
                                       "data": {"message": "Unauthorized for this role"}}})


def cartrack_ts(dt):
    """CarTrack's timestamp format, in the account's local time: '2026-12-01 17:27:37+02'."""
    return dt.astimezone(SAST).strftime(FLEET_API_FMT) + "+02"


def local_wall_clock(dt):
    return dt.astimezone(SAST).strftime(FLEET_API_FMT)


def minutes_ago(n):
    return (datetime.now(timezone.utc) - timedelta(minutes=n)).replace(microsecond=0)


def status_item(registration, vehicle_id, event_at):
    return {"registration": registration, "vehicle_id": vehicle_id, "event_ts": cartrack_ts(event_at),
            "location": {"updated": cartrack_ts(event_at), "latitude": -24.1, "longitude": 31.1}}


def event(registration, vehicle_id, event_at, lat=-24.25, lon=31.05, **extra):
    return {"event_id": int(event_at.timestamp()), "registration": registration, "vehicle_id": vehicle_id,
            "event_ts": cartrack_ts(event_at), "latitude": lat, "longitude": lon, "speed": 40,
            "ignition": True, "odometer": 123456, "position_description": "Somewhere", **extra}


def events_page(items, page=1, last_page=1):
    return httpx.Response(200, json={"data": items, "meta": {"current_page": page, "last_page": last_page}})


def make_integration(base_url=API_ROOT, with_auth=True):
    configurations = []
    if with_auth:
        configurations.append(SimpleNamespace(action=SimpleNamespace(value="auth"),
                                              data={"username": "TEST00001", "password": "not-a-real-key"}))
    return SimpleNamespace(id=uuid.uuid4(), base_url=base_url, configurations=configurations)


class InMemoryState:
    def __init__(self):
        self.values = {}

    async def get_state(self, integration_id, action_id, source_id="no-source"):
        return dict(self.values.get((integration_id, action_id, source_id), {}))

    async def set_state(self, integration_id, action_id, state, source_id="no-source"):
        self.values[(integration_id, action_id, source_id)] = dict(state)

    def set_cursor(self, integration, registration, at):
        self.values[(str(integration.id), "pull_observations", registration)] = {
            "latest_recorded_at": at.isoformat()}

    def cursor(self, integration, registration):
        saved = self.values.get((str(integration.id), "pull_observations", registration))
        return datetime.fromisoformat(saved["latest_recorded_at"]) if saved else None


@pytest.fixture(autouse=True)
def no_retry_waits():
    stamina.set_testing(True, attempts=2)
    yield
    stamina.set_testing(False)


@pytest.fixture
def state(mocker):
    store = InMemoryState()
    mocker.patch.object(handlers, "state_manager", store)
    return store


@pytest.fixture
def sent(mocker):
    send = mocker.patch.object(handlers, "send_observations_to_gundi", new_callable=AsyncMock)
    send.return_value = {}
    return send


@pytest.fixture
def activity(mocker):
    publish = mocker.patch("app.services.activity_logger.publish_event", new_callable=AsyncMock)
    return publish


def sent_observations(sent):
    return [o for call in sent.call_args_list for o in call.kwargs["observations"]]


def sent_times(sent):
    return [datetime.fromisoformat(o["recorded_at"]) for o in sent_observations(sent)]


async def pull(integration, lookback_minutes=45):
    return await handlers.action_pull_observations(
        integration=integration, action_config=PullObservationsConfig(lookback_minutes=lookback_minutes))


# Legacy API

@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_positions_are_sent_and_the_cursor_moves(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))
    at = minutes_ago(3)
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(at), "o_latitude": -24.2, "o_longitude": 31.0,
         "o_ignition": "2", "o_event_location": "Gate"}]))
    status_route = respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": []}))
    integration = make_integration()

    result = await pull(integration)

    assert result == {"api": "legacy", "vehicles": 1, "observations_extracted": 1, "vehicles_failed": 0}
    [observation] = sent_observations(sent)
    assert observation["source"] == "ABC123"
    assert observation["location"] == {"lat": -24.2, "lon": 31.0}
    assert observation["additional"]["o_device_id"] == "77"
    assert observation["additional"]["o_ignition"] == "2"
    assert observation["additional"]["o_event_location"] == "Gate"
    assert datetime.fromisoformat(observation["recorded_at"]) == at
    assert sent.call_args.kwargs["integration_id"] == str(integration.id)
    assert state.cursor(integration, "ABC123") == at
    assert route.calls[0].request.headers["authorization"].startswith("Basic ")
    assert not status_route.called


@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_starts_at_the_cursor_and_skips_the_position_it_points_at(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))
    cursor, new = minutes_ago(10), minutes_ago(2)
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(cursor), "o_latitude": -24.2, "o_longitude": 31.0},
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(new), "o_latitude": -24.2, "o_longitude": 31.0}]))
    integration = make_integration()
    state.set_cursor(integration, "ABC123", cursor)

    await pull(integration)

    assert sent_times(sent) == [new]
    assert datetime.fromisoformat(route.calls[0].request.url.params["start_ts"]) == cursor


@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_never_looks_back_further_than_the_lookback(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))
    integration = make_integration()
    state.set_cursor(integration, "ABC123", minutes_ago(60 * 24))

    await pull(integration, lookback_minutes=45)

    start = datetime.fromisoformat(route.calls[0].request.url.params["start_ts"])
    assert timedelta(minutes=44) < datetime.now(timezone.utc) - start <= timedelta(minutes=46)


@pytest.mark.asyncio
@respx.mock
async def test_one_vehicle_failing_does_not_stop_the_others(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "1", "out_registration": "GOOD1"}, {"out_vehicle_id": "2", "out_registration": "BAD2"}]))
    at = minutes_ago(3)

    def route_for(request):
        if request.url.params["reg"] == "BAD2":
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json=[{"o_registration": "GOOD1", "o_event_ts": cartrack_ts(at),
                                          "o_latitude": -24.2, "o_longitude": 31.0}])

    respx.get(LEGACY_ROUTE_URL).mock(side_effect=route_for)
    integration = make_integration()

    result = await pull(integration)

    assert result["observations_extracted"] == 1
    assert result["vehicles_failed"] == 1
    assert [o["source"] for o in sent_observations(sent)] == ["GOOD1"]
    warning = [c.kwargs["event"] for c in activity.call_args_list
               if type(c.kwargs["event"]).__name__ == "IntegrationActionCustomLog"]
    assert warning and "1 of 2 vehicles" in warning[0].payload.title


@pytest.mark.asyncio
@respx.mock
async def test_server_error_on_the_vehicle_list_does_not_trigger_the_fallback(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(503, text="unavailable"))
    status_route = respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": []}))

    with pytest.raises(IntegrationBadResponseError) as error:
        await pull(make_integration())

    assert "503" in str(error.value)
    assert not status_route.called


@pytest.mark.asyncio
@respx.mock
async def test_unreachable_cartrack_is_retried_then_reported_as_a_connection_error(state, sent, activity):
    list_route = respx.get(LEGACY_LIST_URL).mock(side_effect=httpx.ConnectTimeout("timed out"))

    with pytest.raises(IntegrationConnectionError):
        await pull(make_integration())

    assert list_route.call_count == 2


# Fleet API fallback

@pytest.mark.asyncio
@respx.mock
async def test_role_rejection_falls_back_to_status_and_events(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    first, second = minutes_ago(8), minutes_ago(3)
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, second), event("ABC123", 77, first)]))
    integration = make_integration()

    result = await pull(integration)

    assert result == {"api": "fleet", "vehicles": 1, "observations_extracted": 2}
    assert sent_times(sent) == [first, second]
    observation = sent_observations(sent)[0]
    assert observation["source"] == "ABC123"
    assert observation["location"] == {"lat": -24.25, "lon": 31.05}
    assert observation["additional"]["o_device_id"] == "77"
    assert observation["additional"]["o_event_location"] == "Somewhere"
    # The legacy API reports ignition as "2" (on) / "1" (off); keep that encoding.
    assert observation["additional"]["o_ignition"] == "2"
    assert state.cursor(integration, "ABC123") == second


@pytest.mark.asyncio
@respx.mock
async def test_events_window_is_sent_in_account_local_time(state, sent, activity):
    # CarTrack reads start_timestamp/end_timestamp as account-local wall-clock time, with no offset.
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    events_route = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(make_integration())

    assert events_route.called
    starts = [datetime.strptime(c.request.url.params["start_timestamp"], FLEET_API_FMT) for c in events_route.calls]
    ends = [datetime.strptime(c.request.url.params["end_timestamp"], FLEET_API_FMT) for c in events_route.calls]
    local_now = datetime.now(SAST).replace(tzinfo=None)
    assert abs((max(ends) - local_now).total_seconds()) < 60
    assert timedelta(minutes=44) < max(ends) - min(starts) <= timedelta(minutes=46)
    for c in events_route.calls:
        assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", c.request.url.params["start_timestamp"])


@pytest.mark.asyncio
@respx.mock
async def test_fallback_only_sends_events_newer_than_the_vehicle_cursor(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(2))]}))
    old, cursor, new = minutes_ago(9), minutes_ago(6), minutes_ago(2)
    respx.get(EVENTS_URL).mock(return_value=events_page(
        [event("ABC123", 77, old), event("ABC123", 77, cursor), event("ABC123", 77, new)]))
    integration = make_integration()
    state.set_cursor(integration, "ABC123", cursor)

    await pull(integration)

    assert sent_times(sent) == [new]


@pytest.mark.asyncio
@respx.mock
async def test_fallback_follows_event_pagination(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(2))]}))
    older, newer = minutes_ago(4), minutes_ago(2)

    def newest_first_one_per_page(request):
        # Page 1 holds the newer event, so reading page 2 must not be skipped or filtered away.
        item = newer if request.url.params.get("page", "1") == "1" else older
        return events_page([event("ABC123", 77, item)], page=int(request.url.params.get("page", 1)), last_page=2)

    respx.get(EVENTS_URL).mock(side_effect=newest_first_one_per_page)

    await pull(make_integration())

    assert sent_times(sent) == [older, newer]


@pytest.mark.asyncio
@respx.mock
async def test_fallback_skips_the_events_call_when_no_vehicle_has_a_new_fix(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    last_fix = minutes_ago(30)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, last_fix)]}))
    events_route = respx.get(EVENTS_URL).mock(return_value=events_page([]))
    integration = make_integration()
    state.set_cursor(integration, "ABC123", last_fix)

    result = await pull(integration)

    assert result["observations_extracted"] == 0
    assert not events_route.called
    assert not sent.called


@pytest.mark.asyncio
@respx.mock
async def test_fallback_skips_the_events_call_when_the_latest_fix_is_older_than_the_lookback(state, sent, activity):
    # A parked fleet with no saved cursors: the 45 minute window cannot contain anything.
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(180))]}))
    events_route = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(make_integration())

    assert not events_route.called


@pytest.mark.asyncio
@respx.mock
async def test_fallback_reports_ignition_off_like_the_legacy_api(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(2))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, minutes_ago(2), ignition=False)]))

    await pull(make_integration())

    assert sent_observations(sent)[0]["additional"]["o_ignition"] == "1"


@pytest.mark.asyncio
@respx.mock
async def test_fallback_skips_events_without_a_position_or_known_vehicle(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(2))]}))
    good = minutes_ago(2)
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("ABC123", 77, minutes_ago(5), lat=None, lon=None),
        event("UNKNOWN", 99, minutes_ago(4)),
        event("ABC123", 77, good),
    ]))

    await pull(make_integration())

    assert sent_times(sent) == [good]


@pytest.mark.asyncio
@respx.mock
async def test_second_poll_starts_the_window_at_the_cursor_saved_by_the_first_poll(state, sent, activity):
    # The saved cursor keeps CarTrack's own offset (+02). Converting it to the account's
    # wall-clock time must not shift it by the offset a second time.
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    first_fix, second_fix = minutes_ago(8), minutes_ago(1)
    status_route = respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, first_fix)]}))
    events_route = respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, first_fix)]))
    integration = make_integration()

    await pull(integration)
    assert sent_times(sent) == [first_fix]

    sent.reset_mock()
    status_route.mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, second_fix)]}))
    events_route.mock(return_value=events_page([event("ABC123", 77, first_fix), event("ABC123", 77, second_fix)]))
    calls_in_first_poll = len(events_route.calls)

    await pull(integration)

    assert sent_times(sent) == [second_fix]
    assert len(events_route.calls) == calls_in_first_poll + 1
    params = events_route.calls[-1].request.url.params
    assert params["start_timestamp"] == local_wall_clock(first_fix)


@pytest.mark.asyncio
@respx.mock
async def test_a_vehicle_that_is_up_to_date_does_not_hide_another_vehicles_new_fix(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    a_cursor, b_cursor, b_fix = minutes_ago(5), minutes_ago(15), minutes_ago(10)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("AAA111", 1, a_cursor), status_item("BBB222", 2, b_fix)]}))
    events_route = respx.get(EVENTS_URL).mock(return_value=events_page(
        [event("AAA111", 1, a_cursor), event("BBB222", 2, b_fix)]))
    integration = make_integration()
    state.set_cursor(integration, "AAA111", a_cursor)
    state.set_cursor(integration, "BBB222", b_cursor)

    await pull(integration)

    assert [(o["source"], datetime.fromisoformat(o["recorded_at"])) for o in sent_observations(sent)] == \
           [("BBB222", b_fix)]
    assert events_route.calls[0].request.url.params["start_timestamp"] == local_wall_clock(b_cursor)


@pytest.mark.asyncio
@respx.mock
async def test_credentials_rejected_by_both_apis_is_an_auth_error(state, sent, activity):
    unauthorized = httpx.Response(401, json={"error": {"code": 401, "message": "Unauthorized. Not a Subscriber."}})
    respx.get(LEGACY_LIST_URL).mock(return_value=unauthorized)
    status_route = respx.get(STATUS_URL).mock(return_value=unauthorized)

    with pytest.raises(IntegrationAuthError) as error:
        await pull(make_integration())

    assert status_route.called
    assert "401" in str(error.value)
    assert "Not a Subscriber" in str(error.value)
    failed = [c.kwargs["event"] for c in activity.call_args_list
              if type(c.kwargs["event"]).__name__ == "IntegrationActionFailed"]
    assert failed and "not-a-real-key" not in failed[0].json()


@pytest.mark.asyncio
@respx.mock
async def test_events_rejected_is_an_auth_error(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(2))]}))
    respx.get(EVENTS_URL).mock(return_value=ROLE_REJECTION)

    with pytest.raises(IntegrationAuthError) as error:
        await pull(make_integration())

    assert "403" in str(error.value)
    assert not sent.called


# Configuration

@pytest.mark.asyncio
async def test_missing_base_url_is_a_configuration_error(state, sent, activity):
    with pytest.raises(IntegrationConfigurationError):
        await pull(make_integration(base_url=""))


@pytest.mark.asyncio
async def test_missing_credentials_is_a_configuration_error(state, sent, activity):
    with pytest.raises(IntegrationConfigurationError):
        await pull(make_integration(with_auth=False))


def test_password_is_a_secret():
    schema = AuthenticateConfig.schema()
    assert schema["properties"]["password"]["format"] == "password"
    config = AuthenticateConfig(username="TEST00001", password="not-a-real-key")
    assert "not-a-real-key" not in repr(config)


# Auth action

@pytest.mark.asyncio
@respx.mock
async def test_auth_accepts_credentials_the_legacy_api_takes():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))

    result = await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key"))

    assert result == {"valid_credentials": True, "api": "legacy", "vehicle_count": 1}


@pytest.mark.asyncio
@respx.mock
async def test_auth_accepts_credentials_only_the_fleet_api_takes():
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        status_item("ABC123", 77, minutes_ago(2)), status_item("DEF456", 78, minutes_ago(2))]}))

    result = await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key"))

    assert result == {"valid_credentials": True, "api": "fleet", "vehicle_count": 2}


@pytest.mark.asyncio
@respx.mock
async def test_auth_rejects_credentials_neither_api_takes():
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "Bad login"}}))

    result = await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key"))

    assert result["valid_credentials"] is False
    assert "Bad login" in result["error"]


@pytest.mark.asyncio
async def test_auth_without_a_base_url_is_invalid():
    result = await handlers.action_auth(integration=make_integration(base_url=None), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key"))

    assert result["valid_credentials"] is False
