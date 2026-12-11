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
import pydantic
import pytest
import respx
import stamina

from app import settings
from app.actions import client, handlers
from app.services.activity_logger import ephemeral_run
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


def make_integration(base_url=API_ROOT, with_auth=True, connection_url=None):
    configurations = []
    if with_auth:
        auth_data = {"username": "TEST00001", "password": "not-a-real-key"}
        if connection_url is not None:
            auth_data["connection_url"] = connection_url
        configurations.append(SimpleNamespace(action=SimpleNamespace(value="auth"), data=auth_data))
    return SimpleNamespace(id=uuid.uuid4(), base_url=base_url, configurations=configurations)


class InMemoryState:
    def __init__(self):
        self.values = {}

    async def get_state(self, integration_id, action_id, source_id="no-source"):
        return dict(self.values.get((integration_id, action_id, source_id), {}))

    async def set_state(self, integration_id, action_id, state, source_id="no-source"):
        self.values[(integration_id, action_id, source_id)] = dict(state)

    async def set_if_absent(self, integration_id, action_id, *, ttl_seconds, source_id="no-source"):
        key = (integration_id, action_id, source_id)
        if key in self.values:
            return False
        self.values[key] = {"ttl_seconds": ttl_seconds}
        return True

    async def delete_state(self, integration_id, action_id, source_id="no-source"):
        self.values.pop((integration_id, action_id, source_id), None)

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


async def pull(integration, lookback_minutes=45, **config):
    return await handlers.action_pull_observations(
        integration=integration,
        action_config=PullObservationsConfig(lookback_minutes=lookback_minutes, **config))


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
    # The run ends a minute short of now (SETTLE_MARGIN) and looks back 45 minutes from there.
    assert timedelta(minutes=45) < datetime.now(timezone.utc) - start <= timedelta(minutes=47)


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
    # The run ends a minute short of now (SETTLE_MARGIN).
    assert 0 < (local_now - max(ends)).total_seconds() < 120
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


@pytest.mark.asyncio
@respx.mock
async def test_connection_url_wins_over_the_integration_base_url(state, sent, activity):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(make_integration(base_url="https://wrong-region.cartrack.example/rest", connection_url=API_ROOT))

    assert vehicle_list.called


@pytest.mark.asyncio
@respx.mock
async def test_connection_url_is_enough_without_an_integration_base_url(state, sent, activity):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(make_integration(base_url="", connection_url=API_ROOT))

    assert vehicle_list.called


@pytest.mark.asyncio
@pytest.mark.parametrize("blank", ["", "   "])
@respx.mock
async def test_blank_connection_url_falls_back_to_the_integration_base_url(state, sent, activity, blank):
    # Forms save a cleared field as "" rather than leaving it out.
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(make_integration(base_url=API_ROOT, connection_url=blank))

    assert vehicle_list.called


@pytest.mark.asyncio
async def test_blank_connection_url_without_a_base_url_is_a_configuration_error(state, sent, activity):
    with pytest.raises(IntegrationConfigurationError):
        await pull(make_integration(base_url="", connection_url=""))


@pytest.mark.asyncio
async def test_invalid_stored_auth_settings_are_a_configuration_error_that_hides_the_values(state, sent, activity):
    integration = make_integration(connection_url="not a url")
    integration.configurations[0].data["password"] = ["not-a-real-key"]  # not a string either

    with pytest.raises(IntegrationConfigurationError) as raised:
        await pull(integration)

    message = str(raised.value)
    assert "connection_url" in message and "password" in message
    assert "not a url" not in message and "not-a-real-key" not in message
    assert raised.value.__cause__ is None


def test_blank_connection_url_is_unset():
    for blank in ("", "  "):
        config = AuthenticateConfig(username="TEST00001", password="not-a-real-key", connection_url=blank)
        assert config.connection_url is None


@pytest.mark.parametrize("url", ["http://fleetapi-za.cartrack.example/rest", "HTTP://fleetapi-za.cartrack.example/rest"])
def test_connection_url_must_use_https(url):
    # The login and API key go out as HTTP Basic auth on every request.
    with pytest.raises(pydantic.ValidationError, match="https"):
        AuthenticateConfig(username="TEST00001", password="not-a-real-key", connection_url=url)


def test_connection_url_accepts_https():
    config = AuthenticateConfig(username="TEST00001", password="not-a-real-key", connection_url=API_ROOT)
    assert config.connection_url == API_ROOT


@pytest.mark.asyncio
async def test_stored_http_connection_url_is_a_configuration_error(state, sent, activity):
    with pytest.raises(IntegrationConfigurationError, match="connection_url"):
        await pull(make_integration(connection_url="http://fleetapi-za.cartrack.example/rest"))


def test_connection_url_is_optional_and_must_be_a_url():
    schema = AuthenticateConfig.schema()
    assert schema["properties"]["connection_url"]["title"] == "Connection URL"
    assert "connection_url" not in schema.get("required", [])
    assert AuthenticateConfig.ui_schema()["ui:order"][0] == "connection_url"
    with pytest.raises(pydantic.ValidationError):
        AuthenticateConfig(username="TEST00001", password="not-a-real-key", connection_url="not a url")


@pytest.mark.parametrize("value", [None, "", "   "])
def test_subject_type_defaults_to_truck(value):
    assert PullObservationsConfig(subject_type=value).subject_type == "truck"
    assert PullObservationsConfig().subject_type == "truck"
    assert "subject_type" not in PullObservationsConfig.schema().get("required", [])


def test_subject_type_is_trimmed():
    assert PullObservationsConfig(subject_type=" car ").subject_type == "car"


@pytest.mark.asyncio
@respx.mock
async def test_subject_type_is_sent_with_each_position_when_set(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(minutes_ago(3)), "o_latitude": -24.2,
         "o_longitude": 31.0}]))

    await pull(make_integration(), subject_type="security_vehicle")

    assert [o["subject_type"] for o in sent_observations(sent)] == ["security_vehicle"]


@pytest.mark.asyncio
@respx.mock
async def test_truck_is_sent_when_no_subject_type_is_set(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(minutes_ago(3)), "o_latitude": -24.2,
         "o_longitude": 31.0}]))

    await pull(make_integration())

    assert [o["subject_type"] for o in sent_observations(sent)] == ["truck"]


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
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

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


@pytest.fixture
def draft_run():
    """Run the handler as the runner does for a draft (ephemeral) integration."""
    token = ephemeral_run.set(True)
    yield
    ephemeral_run.reset(token)


@pytest.fixture
def url_policy_on(mocker):
    mocker.patch.object(settings, "EPHEMERAL_BASE_URL_BLOCK_PRIVATE_ADDRESSES", True)
    mocker.patch.object(settings, "EPHEMERAL_BASE_URL_ALLOWLIST", [])


def resolve_to(mocker, address):
    return mocker.patch("app.services.url_policy._resolve_addresses", AsyncMock(return_value=[address]))


async def auth_with_connection_url(connection_url):
    return await handlers.action_auth(integration=make_integration(base_url=API_ROOT), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key", connection_url=connection_url))


@pytest.mark.asyncio
@respx.mock(assert_all_called=False)
async def test_draft_auth_refuses_a_connection_url_on_a_private_address(mocker, draft_run, url_policy_on, respx_mock):
    resolve_to(mocker, "169.254.169.254")
    anything = respx_mock.route().mock(return_value=httpx.Response(200, json=[]))

    result = await auth_with_connection_url("https://metadata.internal.example/latest")

    assert result["valid_credentials"] is False
    assert "Connection URL" in result["error"] and "private or reserved" in result["error"]
    assert not anything.called


@pytest.mark.asyncio
@respx.mock(assert_all_called=False)
async def test_draft_auth_refuses_a_connection_url_outside_the_allowlist(mocker, draft_run, url_policy_on, respx_mock):
    mocker.patch.object(settings, "EPHEMERAL_BASE_URL_ALLOWLIST", ["fleetapi-za.cartrack.example"])
    resolve_to(mocker, "93.184.216.34")
    anything = respx_mock.route().mock(return_value=httpx.Response(200, json=[]))

    result = await auth_with_connection_url("https://elsewhere.example/rest")

    assert result["valid_credentials"] is False
    assert "allowlist" in result["error"]
    assert not anything.called


@pytest.mark.asyncio
@respx.mock
async def test_draft_auth_uses_a_connection_url_the_policy_allows(mocker, draft_run, url_policy_on):
    resolve_to(mocker, "93.184.216.34")
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    result = await auth_with_connection_url(API_ROOT)

    assert result == {"valid_credentials": True, "api": "legacy", "vehicle_count": 0}


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("policy_on, is_draft", [(False, True), (True, False)])
async def test_connection_url_is_not_checked_when_the_runner_would_not_check_a_base_url(
        mocker, policy_on, is_draft):
    mocker.patch.object(settings, "EPHEMERAL_BASE_URL_BLOCK_PRIVATE_ADDRESSES", policy_on)
    resolver = resolve_to(mocker, "169.254.169.254")
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))
    token = ephemeral_run.set(is_draft)
    try:
        result = await auth_with_connection_url(API_ROOT)
    finally:
        ephemeral_run.reset(token)

    assert result["valid_credentials"] is True
    assert not resolver.called


@pytest.mark.asyncio
@respx.mock
async def test_auth_uses_the_connection_url_it_is_given():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "77", "out_registration": "ABC123"}]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    result = await handlers.action_auth(integration=make_integration(base_url=None), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key", connection_url=API_ROOT))

    assert result == {"valid_credentials": True, "api": "legacy", "vehicle_count": 1}


# Review fixes

def activity_warnings(activity):
    return [c.kwargs["event"].payload.title for c in activity.call_args_list
            if type(c.kwargs["event"]).__name__ == "IntegrationActionCustomLog"]


def legacy_vehicle(registration, vehicle_id="77", **extra):
    return {"out_vehicle_id": vehicle_id, "out_registration": registration, **extra}


def route_point(registration, at):
    return {"o_registration": registration, "o_event_ts": cartrack_ts(at), "o_latitude": -24.2, "o_longitude": 31.0}


@pytest.mark.parametrize("url", [f"{API_ROOT}?region=za", f"{API_ROOT}#top"])
def test_connection_url_must_not_carry_a_query_or_fragment(url):
    with pytest.raises(pydantic.ValidationError, match="API root"):
        AuthenticateConfig(username="TEST00001", password="not-a-real-key", connection_url=url)


@pytest.mark.asyncio
async def test_missing_url_error_names_both_settings(state, sent, activity):
    with pytest.raises(IntegrationConfigurationError) as raised:
        await pull(make_integration(base_url=""))
    assert "Connection URL" in str(raised.value) and "base URL" in str(raised.value)


# Retries and error handling

@pytest.mark.asyncio
@respx.mock
async def test_a_broken_connection_for_one_vehicle_is_retried_then_counted_as_its_failure(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("GOOD1", "1"), legacy_vehicle("BAD2", "2")]))
    at = minutes_ago(3)
    calls = {"BAD2": 0}

    def route_for(request):
        if request.url.params["reg"] == "BAD2":
            calls["BAD2"] += 1
            raise httpx.RemoteProtocolError("peer closed connection")
        return httpx.Response(200, json=[route_point("GOOD1", at)])

    respx.get(LEGACY_ROUTE_URL).mock(side_effect=route_for)

    result = await pull(make_integration())

    assert result["observations_extracted"] == 1 and result["vehicles_failed"] == 1
    assert calls["BAD2"] == 2  # retried (attempts are capped at 2 in tests)
    assert any("1 of 2 vehicles" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("error", [httpx.ReadError("reset"), httpx.WriteError("broken pipe")])
async def test_any_transport_error_on_the_vehicle_list_is_a_connection_error(state, sent, activity, error):
    respx.get(LEGACY_LIST_URL).mock(side_effect=error)

    with pytest.raises(IntegrationConnectionError, match="Could not reach CarTrack"):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_gundi_being_unreachable_is_not_reported_as_cartrack_on_the_legacy_api(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[route_point("ABC123", minutes_ago(3))]))
    sent.side_effect = httpx.ConnectError("gundi is down")
    integration = make_integration()

    with pytest.raises(httpx.ConnectError, match="gundi is down"):
        await pull(integration)

    assert not any("Could not fetch positions" in title for title in activity_warnings(activity))
    assert state.cursor(integration, "ABC123") is None


@pytest.mark.asyncio
@respx.mock
async def test_gundi_being_unreachable_is_not_reported_as_cartrack_on_the_fleet_api(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, minutes_ago(3))]))
    sent.side_effect = httpx.ReadTimeout("gundi is slow")

    with pytest.raises(httpx.ReadTimeout):
        await pull(make_integration())


@pytest.mark.asyncio
async def test_the_retry_budget_outlasts_the_attempts(mocker):
    budgets = []
    real_retry_context = stamina.retry_context

    def spy(**kwargs):
        budgets.append(kwargs)
        return real_retry_context(**kwargs)

    mocker.patch.object(handlers.stamina, "retry_context", side_effect=spy)
    slow = AsyncMock(return_value="ok")

    await handlers._call_with_retries(slow)
    await handlers._call_with_retries(slow, attempts=handlers.FLEET_EVENTS_RETRY_ATTEMPTS,
                                      request_timeout=handlers.client.FLEET_EVENTS_TIMEOUT)

    default, events = budgets
    assert default["timeout"] >= default["attempts"] * handlers.client.DEFAULT_TIMEOUT.read
    assert events["attempts"] == 3
    assert events["timeout"] >= events["attempts"] * handlers.client.FLEET_EVENTS_TIMEOUT.read


# Vehicle list parsing

@pytest.mark.asyncio
@respx.mock
async def test_unreadable_vehicles_in_the_list_are_skipped(state, sent, activity):
    at = minutes_ago(3)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        {"out_vehicle_id": "1", "out_registration": None},              # no registration: skipped
        "not a vehicle",                                                  # not an object: skipped
        legacy_vehicle("NOFIX", "2", out_event_ts="", out_latitude=""),  # never reported: kept
        legacy_vehicle("GOOD", None)]))                                  # no vehicle id: kept
    route = respx.get(LEGACY_ROUTE_URL).mock(side_effect=lambda request: httpx.Response(
        200, json=[route_point(request.url.params["reg"], at)]))

    result = await pull(make_integration())

    assert result["vehicles"] == 2 and result["observations_extracted"] == 2
    assert {r.request.url.params["reg"] for r in route.calls} == {"NOFIX", "GOOD"}
    good = next(o for o in sent_observations(sent) if o["source"] == "GOOD")
    assert good["additional"]["o_device_id"] is None


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("body", [[{"out_registration": None}], {"error": "nope"}])
async def test_a_vehicle_list_with_nothing_readable_is_a_bad_response(state, sent, activity, body):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=body))

    with pytest.raises(IntegrationBadResponseError):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_auth_accepts_credentials_when_one_vehicle_record_is_unreadable():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123"), {"out_registration": None}]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    result = await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key"))

    assert result == {"valid_credentials": True, "api": "legacy", "vehicle_count": 1}


# Legacy request volume

def requests_by_vehicle(route):
    by_vehicle = {}
    for call in route.calls:
        params = call.request.url.params
        by_vehicle.setdefault(params["reg"], []).append(datetime.fromisoformat(params["start_ts"]))
    return by_vehicle


@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_checks_only_the_latest_window_for_vehicles_without_a_newer_fix(state, sent, activity):
    integration = make_integration()
    cursor = minutes_ago(590)
    for registration in ("PARKED", "MOVED"):
        state.set_cursor(integration, registration, cursor)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("PARKED", "1", out_event_ts=cartrack_ts(cursor)),
        legacy_vehicle("OLD", "2", out_event_ts=cartrack_ts(minutes_ago(2000))),  # before the lookback
        legacy_vehicle("MOVED", "3", out_event_ts=cartrack_ts(minutes_ago(2))),
        legacy_vehicle("NAIVE", "4", out_event_ts="2026-12-01 17:27:37")]))       # no offset
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(integration, lookback_minutes=1440)

    requested = requests_by_vehicle(route)
    latest_window = datetime.now(timezone.utc) - timedelta(minutes=62)  # 60 minutes before the run's end
    for parked in ("PARKED", "OLD"):  # one request, for the latest window only
        assert len(requested[parked]) == 1 and requested[parked][0] > latest_window
    assert len(requested["MOVED"]) == 10   # 590 minutes since its cursor, in 60-minute windows
    assert len(requested["NAIVE"]) == 24   # cannot be compared: the whole 1440-minute lookback


@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_still_finds_new_points_when_the_vehicle_list_lags(state, sent, activity):
    integration = make_integration()
    cursor = minutes_ago(30)
    state.set_cursor(integration, "ABC123", cursor)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_event_ts=cartrack_ts(cursor))]))  # stale: says nothing new
    newer = minutes_ago(3)
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[route_point("ABC123", newer)]))

    result = await pull(integration)

    assert result["observations_extracted"] == 1
    assert state.cursor(integration, "ABC123") == newer


# Fleet API

@pytest.mark.asyncio
@respx.mock
async def test_fleet_api_warns_when_status_times_carry_no_offset(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        {"registration": "ABC123", "vehicle_id": 77, "event_ts": "2026-12-01 17:27:37"}]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 0 and not events.called
    assert any("no time zone offset" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_fleet_api_vehicle_without_an_id_has_no_device_id(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    item = status_item("ABC123", None, minutes_ago(3))
    del item["vehicle_id"]
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [item]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", None, minutes_ago(3))]))

    await pull(make_integration())

    assert [o["additional"]["o_device_id"] for o in sent_observations(sent)] == [None]


@pytest.mark.asyncio
@respx.mock
async def test_fleet_api_warns_about_a_registration_shared_by_two_vehicles(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        status_item("UNREG", 1, minutes_ago(3)), status_item("UNREG", 2, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([event("UNREG", 1, minutes_ago(3))]))

    result = await pull(make_integration())

    assert result["vehicles"] == 1
    assert [o["additional"]["o_device_id"] for o in sent_observations(sent)] == ["1"]
    assert any("more than one CarTrack vehicle" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_pulls_a_shared_registration_once(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("UNREG", "1"), legacy_vehicle("UNREG", "2")]))
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(make_integration())

    assert route.call_count == 1
    assert any("more than one CarTrack vehicle" in title for title in activity_warnings(activity))


# Unexpected response shapes

@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("status_body", [[], ["not", "an", "object"], {"data": {"not": "a list"}}])
async def test_unexpected_status_body_is_a_bad_response(state, sent, activity, status_body):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json=status_body))

    with pytest.raises(IntegrationBadResponseError):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_unreadable_last_page_is_a_bad_response(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=httpx.Response(
        200, json={"data": ["not an event"], "meta": {"last_page": "many"}}))

    with pytest.raises(IntegrationBadResponseError, match="last_page"):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_route_answering_with_an_error_object_counts_as_a_vehicle_failure(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("GOOD1", "1"), legacy_vehicle("BAD2", "2")]))
    at = minutes_ago(3)
    respx.get(LEGACY_ROUTE_URL).mock(side_effect=lambda request: httpx.Response(
        200, json={"error": "no access"} if request.url.params["reg"] == "BAD2" else [route_point("GOOD1", at)]))

    result = await pull(make_integration())

    assert result["vehicles_failed"] == 1 and result["observations_extracted"] == 1


# Overlapping runs

@pytest.mark.asyncio
@respx.mock(assert_all_called=False)
async def test_a_run_stands_down_while_the_previous_one_holds_the_lock(state, sent, activity, respx_mock):
    integration = make_integration()
    anything = respx_mock.route().mock(return_value=httpx.Response(200, json=[]))
    await state.set_if_absent(str(integration.id), "pull_observations", ttl_seconds=540,
                              source_id=handlers.RUN_LOCK_SOURCE_ID)

    result = await pull(integration)

    assert "skipped" in result
    assert not anything.called


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("list_response", [httpx.Response(200, json=[]), httpx.Response(503)])
async def test_the_run_lock_is_released_after_the_run(state, sent, activity, list_response):
    integration = make_integration()
    respx.get(LEGACY_LIST_URL).mock(return_value=list_response)

    try:
        await pull(integration)
    except IntegrationBadResponseError:
        pass

    lock_key = (str(integration.id), "pull_observations", handlers.RUN_LOCK_SOURCE_ID)
    assert lock_key not in state.values


# Second review round

@pytest.mark.asyncio
async def test_a_base_url_without_a_scheme_is_a_configuration_error_and_not_requested(state, sent, activity, mocker):
    get = mocker.spy(httpx.AsyncClient, "get")

    with pytest.raises(IntegrationConfigurationError, match="https://"):
        await pull(make_integration(base_url="fleetapi-za.cartrack.example/rest"))

    assert get.call_count == 0


@pytest.mark.asyncio
async def test_a_url_httpx_cannot_use_is_a_configuration_error_and_not_retried(mocker):
    # Real httpx: it refuses the URL before connecting anywhere (respx would not reproduce that).
    get = mocker.spy(httpx.AsyncClient, "get")

    with pytest.raises(handlers.CartrackBadUrl):
        await handlers._call_with_retries(handlers.client.get_vehicle_list, "ftp://fleetapi.example/rest", "u", "p")

    assert get.call_count == 1


@pytest.mark.asyncio
async def test_auth_with_a_base_url_without_a_scheme_is_invalid():
    result = await handlers.action_auth(
        integration=make_integration(base_url="fleetapi-za.cartrack.example/rest"),
        action_config=AuthenticateConfig(username="TEST00001", password="not-a-real-key"))

    assert result["valid_credentials"] is False and "https://" in result["error"]


@pytest.mark.asyncio
@respx.mock
async def test_the_run_lock_outlives_the_runners_limit_for_a_run(state, sent, activity, mocker):
    from app import settings as app_settings
    granted = []
    real_set_if_absent = state.set_if_absent

    async def spy(*args, **kwargs):
        granted.append(kwargs["ttl_seconds"])
        return await real_set_if_absent(*args, **kwargs)

    mocker.patch.object(state, "set_if_absent", side_effect=spy)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(make_integration())

    assert granted == [app_settings.MAX_ACTION_EXECUTION_TIME + handlers.RUN_LOCK_TTL_MARGIN_SECONDS]


@pytest.mark.asyncio
@respx.mock
async def test_a_failed_lock_release_does_not_hide_the_runs_error(state, sent, activity, mocker):
    mocker.patch.object(state, "delete_state", AsyncMock(side_effect=ConnectionError("redis is down")))
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "Bad login"}}))

    with pytest.raises(IntegrationAuthError):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_a_failed_lock_release_does_not_hide_the_runs_result(state, sent, activity, mocker):
    mocker.patch.object(state, "delete_state", AsyncMock(side_effect=ConnectionError("redis is down")))
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    result = await pull(make_integration())

    assert result["vehicles"] == 0


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("body", [False, 0, ""])
async def test_a_falsy_non_list_vehicle_list_is_a_bad_response(state, sent, activity, body):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=body))

    with pytest.raises(IntegrationBadResponseError):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("body", [b"null", b"[]", b"{}"])
async def test_an_empty_route_body_means_no_points(state, sent, activity, body):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(
        200, content=body, headers={"content-type": "application/json"}))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 0 and result["vehicles_failed"] == 0


# Third review round: http base URL, CarTrack 5xx and 429

@pytest.mark.asyncio
async def test_an_http_base_url_is_a_configuration_error_and_not_requested(state, sent, activity, mocker):
    get = mocker.spy(httpx.AsyncClient, "get")

    with pytest.raises(IntegrationConfigurationError, match="https://"):
        await pull(make_integration(base_url="http://fleetapi-za.cartrack.example/rest"))

    assert get.call_count == 0


@pytest.mark.asyncio
async def test_auth_with_an_http_base_url_is_invalid(mocker):
    get = mocker.spy(httpx.AsyncClient, "get")

    result = await handlers.action_auth(
        integration=make_integration(base_url="http://fleetapi-za.cartrack.example/rest"),
        action_config=AuthenticateConfig(username="TEST00001", password="not-a-real-key"))

    assert result["valid_credentials"] is False and "https://" in result["error"]
    assert get.call_count == 0


@pytest.mark.asyncio
@respx.mock
async def test_an_https_connection_url_is_used_even_when_the_base_url_is_http(state, sent, activity):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(make_integration(base_url="http://wrong-region.cartrack.example/rest", connection_url=API_ROOT))

    assert vehicle_list.called


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("status", [500, 502, 503, 429])
async def test_cartrack_faults_and_throttling_are_retried(state, sent, activity, status):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(side_effect=[
        httpx.Response(status, text="try again"), httpx.Response(200, json=[])])

    result = await pull(make_integration())

    assert result["vehicles"] == 0
    assert vehicle_list.call_count == 2


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("status", [400, 404])
async def test_other_rejections_are_not_retried(state, sent, activity, status):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(status, text="no"))

    with pytest.raises(IntegrationBadResponseError):
        await pull(make_integration())

    assert vehicle_list.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_credentials_rejection_is_not_retried(state, sent, activity):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    status_route = respx.get(STATUS_URL).mock(return_value=httpx.Response(401, json={"error": {"message": "Bad"}}))

    with pytest.raises(IntegrationAuthError):
        await pull(make_integration())

    assert vehicle_list.call_count == 1 and status_route.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_an_events_page_that_fails_with_500_once_is_retried(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    at = minutes_ago(3)
    calls = []

    def first_call_fails(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(500, text="response too large")
        return events_page([event("ABC123", 77, at)])

    events = respx.get(EVENTS_URL).mock(side_effect=first_call_fails)

    result = await pull(make_integration())

    assert result["observations_extracted"] == 1
    # The 45-minute lookback is three 15-minute windows; the first window's request is retried.
    assert events.call_count == 4
    assert calls[0].url.params["start_timestamp"] == calls[1].url.params["start_timestamp"]


@pytest.mark.asyncio
@respx.mock
async def test_an_events_page_that_keeps_failing_with_500_is_a_bad_response(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    events = respx.get(EVENTS_URL).mock(return_value=httpx.Response(500, text="response too large"))

    with pytest.raises(IntegrationBadResponseError, match="500"):
        await pull(make_integration())

    assert events.call_count == 2  # attempts are capped at 2 in tests


# PR review (chrisdoehring)

def route_between(points):
    """A get_simple_route mock that answers with the points inside the requested window."""
    def answer(request):
        start = datetime.fromisoformat(request.url.params["start_ts"])
        end = datetime.fromisoformat(request.url.params["end_ts"])
        return httpx.Response(200, json=[route_point(request.url.params["reg"], at)
                                         for at in points if start <= at <= end])
    return answer


@pytest.mark.asyncio
@respx.mock
async def test_a_vehicle_with_unreadable_details_is_still_pulled(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_latitude="N/A", out_event_ts="0000-00-00 00:00:00", out_speed=["?"])]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[route_point("ABC123", minutes_ago(3))]))

    result = await pull(make_integration())

    assert result["vehicles"] == 1 and result["observations_extracted"] == 1
    assert not activity_warnings(activity)


@pytest.mark.asyncio
@respx.mock
async def test_vehicle_records_without_a_registration_are_reported(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123"), {"out_vehicle_id": "9", "out_registration": None}, "junk"]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    result = await pull(make_integration())

    assert result["vehicles"] == 1
    assert any("2 records in the CarTrack vehicle list" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_unreadable_route_points_are_reported_but_points_without_a_position_are_not(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": "not a time", "o_latitude": -24.2, "o_longitude": 31.0},
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(minutes_ago(4))},       # no position: expected
        route_point("ABC123", minutes_ago(3))]))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 1
    assert [t for t in activity_warnings(activity) if "could not be read" in t] == [
        "1 track points from CarTrack could not be read or had coordinates out of range, and were skipped. "
        "If every point is affected, CarTrack may have changed its response format"]


@pytest.mark.asyncio
@respx.mock
async def test_a_legacy_run_where_no_point_can_be_read_says_so(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": "2026/12/01 17h27", "o_latitude": -24.2, "o_longitude": 31.0}]))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 0
    assert any("could not be read" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_unreadable_fleet_events_are_reported_but_events_without_a_position_are_not(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    ignition_only = event("ABC123", 77, minutes_ago(5), lat=None, lon=None)
    garbled = {**event("ABC123", 77, minutes_ago(4)), "event_ts": "not a time"}
    respx.get(EVENTS_URL).mock(return_value=events_page([ignition_only, garbled, event("ABC123", 77, minutes_ago(3))]))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 1
    warnings = [t for t in activity_warnings(activity) if "could not be read" in t]
    assert len(warnings) == 1 and warnings[0].startswith("3 track points")  # one per 15-minute window


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("status_body", [
    {"data": None, "error": {"code": 500, "message": "Internal error"}},
    {"error": "Session expired"},
    {},
    {"meta": {"current_page": 1}},
])
async def test_a_fleet_status_without_data_is_a_bad_response(state, sent, activity, status_body):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json=status_body))

    with pytest.raises(IntegrationBadResponseError):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_auth_does_not_accept_credentials_on_a_fleet_error_envelope():
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": None, "error": {"message": "Account suspended"}}))

    with pytest.raises(IntegrationBadResponseError, match="Account suspended"):
        await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
            username="TEST00001", password="not-a-real-key"))


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_events_error_envelope_is_a_bad_response(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=httpx.Response(200, json={"data": None, "error": {"message": "nope"}}))

    with pytest.raises(IntegrationBadResponseError, match="nope"):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_an_explicitly_empty_fleet_is_not_an_error(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": []}))

    assert (await pull(make_integration()))["vehicles"] == 0


@pytest.mark.asyncio
@respx.mock
async def test_fleet_events_of_a_vehicle_the_run_does_not_cover_are_left_for_later(state, sent, activity):
    integration = make_integration()
    behind = minutes_ago(40)
    state.set_cursor(integration, "BEHIND", behind)
    state.set_cursor(integration, "AHEAD", minutes_ago(5))
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        status_item("BEHIND", 1, behind),  # its status lags its events: not outstanding
        status_item("AHEAD", 2, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("BEHIND", 1, minutes_ago(3)), event("AHEAD", 2, minutes_ago(3))]))

    await pull(integration)

    # The run starts 5 minutes back for AHEAD; BEHIND's events from 40 to 5 minutes back are not in
    # it, so BEHIND's newer event is not taken either, and its cursor stays put until its status
    # shows the newer fix.
    assert [o["source"] for o in sent_observations(sent)] == ["AHEAD"]
    assert state.cursor(integration, "BEHIND") == behind


@pytest.mark.asyncio
@respx.mock
async def test_fleet_events_of_a_vehicle_the_run_covers_are_sent(state, sent, activity):
    integration = make_integration()
    behind = minutes_ago(40)
    state.set_cursor(integration, "BEHIND", behind)
    state.set_cursor(integration, "AHEAD", behind)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        {"registration": "BEHIND", "vehicle_id": 1, "event_ts": None},
        status_item("AHEAD", 2, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("BEHIND", 1, minutes_ago(3)), event("AHEAD", 2, minutes_ago(3))]))

    await pull(integration)

    assert sorted(o["source"] for o in sent_observations(sent)) == ["AHEAD", "BEHIND"]


@pytest.mark.asyncio
@respx.mock
async def test_legacy_api_fetches_the_whole_span_when_a_lagging_vehicle_list_hides_new_points(state, sent, activity):
    integration = make_integration()
    cursor = minutes_ago(300)
    state.set_cursor(integration, "ABC123", cursor)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_event_ts=cartrack_ts(cursor))]))  # stale by hours
    older, newer = minutes_ago(200), minutes_ago(3)
    respx.get(LEGACY_ROUTE_URL).mock(side_effect=route_between([older, newer]))

    result = await pull(integration, lookback_minutes=1440)

    assert result["observations_extracted"] == 2
    assert sent_times(sent) == [older, newer]
    assert state.cursor(integration, "ABC123") == newer


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_event_repeated_across_pages_is_sent_once(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    first, repeated = minutes_ago(4), minutes_ago(3)

    def pages(request):
        if request.url.params["page"] == "1":
            return events_page([event("ABC123", 77, first), event("ABC123", 77, repeated)], page=1, last_page=2)
        return events_page([event("ABC123", 77, repeated)], page=2, last_page=2)

    respx.get(EVENTS_URL).mock(side_effect=pages)

    await pull(make_integration())

    assert sent_times(sent) == [first, repeated]


@pytest.mark.asyncio
@respx.mock
async def test_no_content_means_no_data(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(204))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 0 and result["vehicles_failed"] == 0


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_vehicle_without_a_usable_fix_starts_the_run_at_its_own_cursor(state, sent, activity):
    integration = make_integration()
    behind = minutes_ago(40)
    state.set_cursor(integration, "NOFIX", behind)
    state.set_cursor(integration, "AHEAD", minutes_ago(5))
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        {"registration": "NOFIX", "vehicle_id": 1, "event_ts": ""},
        status_item("AHEAD", 2, minutes_ago(3))]}))
    older = minutes_ago(30)
    events = respx.get(EVENTS_URL).mock(side_effect=lambda request: events_page(
        [event("NOFIX", 1, older)] if request.url.params["page"] == "1" else []))

    await pull(integration)

    starts = sorted(datetime.strptime(c.request.url.params["start_timestamp"], FLEET_API_FMT) for c in events.calls)
    assert starts[0] == datetime.strptime(local_wall_clock(behind), FLEET_API_FMT)
    assert state.cursor(integration, "NOFIX") == older


@pytest.mark.asyncio
@respx.mock
async def test_a_probe_that_finds_new_points_counts_unreadable_points_once(state, sent, activity):
    integration = make_integration()
    cursor = minutes_ago(300)
    state.set_cursor(integration, "ABC123", cursor)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_event_ts=cartrack_ts(cursor))]))
    recent = minutes_ago(3)
    garbled = {"o_registration": "ABC123", "o_event_ts": "not a time", "o_latitude": -24.2, "o_longitude": 31.0}

    def route(request):
        start = datetime.fromisoformat(request.url.params["start_ts"])
        end = datetime.fromisoformat(request.url.params["end_ts"])
        return httpx.Response(200, json=[route_point("ABC123", recent), garbled] if start <= recent <= end else [])

    respx.get(LEGACY_ROUTE_URL).mock(side_effect=route)

    await pull(integration, lookback_minutes=1440)

    assert sent_times(sent) == [recent]
    assert any(t.startswith("1 track points") for t in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_a_repeated_legacy_point_is_sent_once(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    at = minutes_ago(3)
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(
        200, json=[route_point("ABC123", at), route_point("ABC123", at)]))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 1


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("status", [200, 204])
async def test_an_empty_vehicle_list_response_is_a_bad_response_not_an_empty_fleet(state, sent, activity, status):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(status))

    with pytest.raises(IntegrationBadResponseError, match="empty response"):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_an_empty_fleet_status_response_is_a_bad_response(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(204))

    with pytest.raises(IntegrationBadResponseError, match="empty response"):
        await pull(make_integration())


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", [f"{API_ROOT}?region=za", f"{API_ROOT}#top"])
async def test_a_base_url_with_a_query_or_fragment_is_a_configuration_error(state, sent, activity, base_url):
    with pytest.raises(IntegrationConfigurationError, match="API root"):
        await pull(make_integration(base_url=base_url))


# Second PR review (chrisdoehring)

@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_vehicle_without_a_fix_does_not_hold_every_run_at_the_lookback(state, sent, activity):
    integration = make_integration()
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    fixes = iter([minutes_ago(3), minutes_ago(2)])  # MOVING moves between the runs
    moving = {}

    def status(request):
        moving["fix"] = next(fixes)
        return httpx.Response(200, json={"data": [
            {"registration": "NEW", "vehicle_id": 1, "event_ts": None},  # newly installed: never reported
            status_item("MOVING", 2, moving["fix"])]})

    respx.get(STATUS_URL).mock(side_effect=status)
    events = respx.get(EVENTS_URL).mock(side_effect=lambda request: events_page([event("MOVING", 2, moving["fix"])]))

    await pull(integration, lookback_minutes=1440)
    first_run = events.call_count
    await pull(integration, lookback_minutes=1440)

    assert first_run == 96                      # the first run reads NEW's whole lookback once
    assert events.call_count - first_run == 1   # later runs start where the last one stopped


@pytest.mark.asyncio
@respx.mock
async def test_checked_through_is_saved_per_window(state, sent, activity):
    integration = make_integration()
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        {"registration": "NEW", "vehicle_id": 1, "event_ts": None}, status_item("MOVING", 2, minutes_ago(2))]}))
    calls = []

    def fail_on_the_third_window(request):
        calls.append(request)
        if len(calls) == 3:
            return httpx.Response(400, text="stop")  # not retried: the run ends here
        return events_page([])

    respx.get(EVENTS_URL).mock(side_effect=fail_on_the_third_window)

    with pytest.raises(IntegrationBadResponseError):
        await pull(integration)

    saved = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "NEW")]["checked_through"]
    second_window_end = datetime.strptime(calls[1].url.params["end_timestamp"], FLEET_API_FMT)
    saved_local = datetime.fromisoformat(saved).astimezone(SAST).replace(tzinfo=None)
    assert abs((saved_local - second_window_end).total_seconds()) < 1


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("event_ts, reason", [
    (None, "are missing"),
    ("not a time", "could not be read"),
])
async def test_fleet_api_warns_when_no_status_has_a_usable_fix_time(state, sent, activity, event_ts, reason):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        {"registration": "ABC123", "vehicle_id": 77, "event_ts": event_ts}]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 0 and not events.called
    assert any(reason in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_routes_refused_for_every_vehicle_fall_back_to_the_fleet_api(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, minutes_ago(3))]))

    result = await pull(make_integration())

    assert result["api"] == "fleet" and result["observations_extracted"] == 1


@pytest.mark.asyncio
@respx.mock
async def test_routes_refused_for_some_vehicles_stay_per_vehicle_failures(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("GOOD1", "1"), legacy_vehicle("BAD2", "2")]))
    respx.get(LEGACY_ROUTE_URL).mock(side_effect=lambda request: ROLE_REJECTION
                                     if request.url.params["reg"] == "BAD2" else httpx.Response(200, json=[]))
    status_route = respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": []}))

    result = await pull(make_integration())

    assert result["api"] == "legacy" and result["vehicles_failed"] == 1
    assert not status_route.called


@pytest.mark.asyncio
@respx.mock
async def test_auth_uses_the_fleet_api_when_the_route_endpoint_refuses_the_credentials():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3)), status_item("DEF456", 78, minutes_ago(3))]}))

    result = await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
        username="TEST00001", password="not-a-real-key"))

    assert result == {"valid_credentials": True, "api": "fleet", "vehicle_count": 2}


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("route_response", [
    httpx.Response(200, json={"error": "odd"}),
    httpx.Response(404, json={"error": "not found"}),
    httpx.Response(500, json={"error": "boom"}),
])
async def test_auth_reports_a_route_check_that_fails_otherwise(route_response):
    # The list works, but every pull would fail at the route endpoint: not valid credentials.
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=route_response)

    with pytest.raises(IntegrationBadResponseError):
        await handlers.action_auth(integration=make_integration(), action_config=AuthenticateConfig(
            username="TEST00001", password="not-a-real-key"))


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("lat, lon", [(91.2, 31.0), (-24.2, 999), (999, 999)])
async def test_a_point_out_of_range_is_skipped_and_reported(state, sent, activity, lat, lon):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    good = minutes_ago(3)
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {"o_registration": "ABC123", "o_event_ts": cartrack_ts(minutes_ago(4)), "o_latitude": lat, "o_longitude": lon},
        route_point("ABC123", good)]))

    result = await pull(make_integration())

    assert sent_times(sent) == [good] and result["vehicles_failed"] == 0
    assert any("could not be read" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_event_out_of_range_is_skipped(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    good = minutes_ago(3)
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("ABC123", 77, minutes_ago(4), lat=-91.0), event("ABC123", 77, good)]))

    await pull(make_integration())

    assert sent_times(sent) == [good]


@pytest.mark.asyncio
@respx.mock
async def test_odd_fleet_records_are_skipped_not_fatal(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        {"registration": {"value": "ODD"}, "vehicle_id": 1, "event_ts": None},
        status_item("ABC123", 77, minutes_ago(3))]}))
    good = minutes_ago(3)
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("ABC123", 77, minutes_ago(4), ignition=[True]), event("ABC123", 77, good, ignition={"on": 1})]))

    result = await pull(make_integration())

    assert result["vehicles"] == 1 and result["observations_extracted"] == 2
    assert [o["additional"]["o_ignition"] for o in sent_observations(sent)] == [None, None]
    assert any("1 records in the CarTrack vehicle status" in title for title in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("body", [{"data": None, "meta": {"last_page": 1}}, {"data": []}])
async def test_an_events_window_with_null_or_empty_data_has_no_events(state, sent, activity, body):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=httpx.Response(200, json=body))

    result = await pull(make_integration())

    assert result["observations_extracted"] == 0


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_vehicle_whose_newest_fix_is_not_a_position_does_not_hold_runs_back(state, sent, activity):
    integration = make_integration()
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    # Its status shows a new fix on each run, but each is an ignition change with no position, so no
    # event ever moves its cursor.
    fixes = iter([minutes_ago(3), minutes_ago(2)])
    respx.get(STATUS_URL).mock(side_effect=lambda request: httpx.Response(200, json={"data": [
        status_item("IGNITION", 1, next(fixes))]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration, lookback_minutes=1440)
    first_run = events.call_count
    await pull(integration, lookback_minutes=1440)

    assert first_run == 96  # its span is read once
    # Its fix changes on every run (a new ignition event), so it is read again, but only from an hour
    # before where its last read stopped: five 15-minute windows, not the whole 1440-minute lookback.
    assert events.call_count - first_run == 5


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_vehicle_whose_fix_is_unchanged_and_not_a_position_is_not_read_again(state, sent, activity):
    integration = make_integration()
    fix = minutes_ago(20)  # longer ago than FIX_EVENT_GRACE: its event is not still to come
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("IGNITION", 1, fix)]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([event("IGNITION", 1, fix, lat=None, lon=None)]))

    await pull(integration)
    first_run = events.call_count
    await pull(integration)

    assert first_run > 0 and events.call_count == first_run


# Review of the second PR round

@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("body", [{"meta": {"last_page": 1}}, {"message": "Service temporarily unavailable"}])
async def test_an_events_window_without_a_data_key_is_a_bad_response(state, sent, activity, body):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=httpx.Response(200, json=body))

    with pytest.raises(IntegrationBadResponseError, match="no data"):
        await pull(make_integration())


@pytest.mark.asyncio
@respx.mock
async def test_a_fix_newer_than_the_windows_read_is_not_marked_read(state, sent, activity):
    integration = make_integration()
    fix = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(seconds=20)  # inside SETTLE_MARGIN
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, fix)]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration)

    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert progress["fix"] is None   # not reached by any window yet
    first_run = events.call_count
    await pull(integration)
    assert events.call_count > first_run  # so the next run reads it


@pytest.mark.asyncio
@respx.mock
async def test_a_fix_reached_by_a_window_is_marked_read(state, sent, activity):
    integration = make_integration()
    fix = minutes_ago(20)  # passed by a window longer than FIX_EVENT_GRACE ago
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, fix)]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration)

    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert datetime.fromisoformat(progress["fix"]) == fix


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("ignition, code", [(True, "2"), (False, "1"), (1, "2"), (0, "1"), (2, None), ("on", None)])
async def test_fleet_ignition_codes(state, sent, activity, ignition, code):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, minutes_ago(3), ignition=ignition)]))

    await pull(make_integration())

    assert [o["additional"]["o_ignition"] for o in sent_observations(sent)] == [code]


@pytest.mark.asyncio
@respx.mock
async def test_falling_back_to_the_fleet_api_warns_about_unreadable_points_once(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    garbled = {**event("ABC123", 77, minutes_ago(4)), "event_ts": "not a time"}
    respx.get(EVENTS_URL).mock(return_value=events_page([garbled, event("ABC123", 77, minutes_ago(3))]))

    await pull(make_integration())

    assert len([t for t in activity_warnings(activity) if "could not be read" in t]) == 1


# Review of the third PR round

@pytest.mark.asyncio
@respx.mock
async def test_route_bounds_are_sent_in_utc(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    await client.get_simple_route(API_ROOT, "user", "key", registration="ABC123",
                                  start_at=minutes_ago(10).astimezone(SAST), end_at=minutes_ago(5))

    params = route.calls.last.request.url.params
    assert params["start_ts"].endswith("+00:00") and params["end_ts"].endswith("+00:00")


@pytest.mark.asyncio
@respx.mock
async def test_a_legacy_vehicle_whose_newest_fix_is_not_a_position_is_read_from_its_last_read(
        state, sent, activity):
    integration = make_integration()
    # The list shows a fix newer than the cursor on each run, but the route has no point for it.
    fixes = iter([minutes_ago(3), minutes_ago(2)])
    respx.get(LEGACY_LIST_URL).mock(side_effect=lambda request: httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_event_ts=cartrack_ts(next(fixes)))]))
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(integration, lookback_minutes=1440)
    first_run = route.call_count
    await pull(integration, lookback_minutes=1440)

    assert first_run == 24  # its span is read once
    # Then from one window before where that read stopped, not over the whole lookback again.
    assert route.call_count - first_run == 2


@pytest.mark.asyncio
@respx.mock
async def test_read_progress_never_moves_back(state, sent, activity):
    integration = make_integration()
    checked_through, fix_read = minutes_ago(5), minutes_ago(10)
    state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "AHEAD")] = {
        "checked_through": checked_through.isoformat(), "fix": fix_read.isoformat()}
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    # FIRST has never been read, so the run starts at the lookback, well before where AHEAD's last
    # read stopped; AHEAD has a new fix, so it is covered from its first window.
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        status_item("FIRST", 1, minutes_ago(3)), status_item("AHEAD", 2, minutes_ago(3))]}))
    # The run fails after its first window.
    respx.get(EVENTS_URL).mock(side_effect=[events_page([])] + [httpx.Response(500)] * 5)

    with pytest.raises(Exception):
        await pull(integration)

    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "AHEAD")]
    assert datetime.fromisoformat(progress["checked_through"]) == checked_through
    assert datetime.fromisoformat(progress["fix"]) == fix_read


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_fix_too_far_ahead_counts_as_read_once_the_run_is_through(state, sent, activity):
    integration = make_integration()
    fix = (datetime.now(timezone.utc) + timedelta(hours=2)).replace(microsecond=0)  # a wrong clock
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, fix)]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration)
    first_run = events.call_count
    await pull(integration)

    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert datetime.fromisoformat(progress["fix"]) == fix
    assert first_run > 0 and events.call_count == first_run


@pytest.mark.asyncio
@respx.mock
async def test_a_garbled_body_is_retried(state, sent, activity):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(side_effect=httpx.DecodingError("broken gzip stream"))

    with pytest.raises(IntegrationConnectionError):
        await pull(make_integration())

    assert vehicle_list.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_other_request_errors_are_bad_responses(state, sent, activity):
    vehicle_list = respx.get(LEGACY_LIST_URL).mock(side_effect=httpx.TooManyRedirects("redirect loop"))

    with pytest.raises(IntegrationBadResponseError, match="vehicle list"):
        await pull(make_integration())

    assert vehicle_list.call_count == 1


def refuse_routes_for(*registrations):
    def answer(request):
        if request.url.params["reg"] in registrations:
            return ROLE_REJECTION
        return httpx.Response(200, json=[])
    return answer


@pytest.mark.asyncio
@respx.mock
async def test_check_credentials_is_legacy_when_any_route_is_allowed():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("A", "1"), legacy_vehicle("B", "2")]))
    respx.get(LEGACY_ROUTE_URL).mock(side_effect=refuse_routes_for("A"))
    status = respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": []}))

    assert await client.check_credentials(API_ROOT, "user", "key") == ("legacy", 2)
    assert not status.called


@pytest.mark.asyncio
@respx.mock
async def test_check_credentials_is_fleet_when_every_route_tried_is_refused():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle(r, str(i)) for i, r in enumerate("ABCDE")]))
    routes = respx.get(LEGACY_ROUTE_URL).mock(side_effect=refuse_routes_for(*"ABCDE"))
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [
        status_item("A", 0, minutes_ago(3))]}))

    assert await client.check_credentials(API_ROOT, "user", "key") == ("fleet", 1)
    assert routes.call_count == client.ROUTE_CHECK_VEHICLES


@pytest.mark.asyncio
@respx.mock
async def test_check_credentials_reports_the_route_refusal_when_fleet_refuses_too():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("A")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=ROLE_REJECTION)

    with pytest.raises(client.CartrackRequestRejected) as raised:
        await client.check_credentials(API_ROOT, "user", "key")

    assert raised.value.what == "vehicle route"


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_fix_corrected_backwards_is_read(state, sent, activity):
    integration = make_integration()
    future_fix = (datetime.now(timezone.utc) + timedelta(hours=2)).replace(microsecond=0)
    corrected = minutes_ago(3)
    fixes = iter([future_fix, corrected])
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(side_effect=lambda request: httpx.Response(200, json={"data": [
        status_item("ABC123", 77, next(fixes))]}))
    respx.get(EVENTS_URL).mock(side_effect=lambda request: events_page([]))

    await pull(integration)
    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, corrected)]))
    await pull(integration)

    assert sent_times(sent) == [corrected]
    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert datetime.fromisoformat(progress["fix"]) == corrected


# Review of the fourth PR round

@pytest.mark.asyncio
@respx.mock
async def test_a_lagging_vehicle_list_does_not_have_the_latest_window_requested_twice(state, sent, activity):
    integration = make_integration()
    cursor = minutes_ago(300)
    state.set_cursor(integration, "ABC123", cursor)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_event_ts=cartrack_ts(cursor))]))  # stale by hours
    older, newer = minutes_ago(200), minutes_ago(3)
    route = respx.get(LEGACY_ROUTE_URL).mock(side_effect=route_between([older, newer]))

    await pull(integration, lookback_minutes=1440)

    # The latest window once, then the 239 minutes from the cursor up to it in 60-minute windows.
    assert route.call_count == 1 + 4
    assert sent_times(sent) == [older, newer]
    assert state.cursor(integration, "ABC123") == newer


@pytest.mark.asyncio
@respx.mock
async def test_a_point_dated_far_in_the_future_is_skipped_and_reported(state, sent, activity):
    integration = make_integration()
    good, bad_clock = minutes_ago(3), (datetime.now(timezone.utc) + timedelta(days=400)).replace(microsecond=0)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        route_point("ABC123", good), route_point("ABC123", bad_clock)]))

    await pull(integration)

    assert sent_times(sent) == [good]
    assert state.cursor(integration, "ABC123") == good  # not pinned to the far future
    assert any("in the future" in t for t in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_fix_a_little_ahead_is_read_again_until_a_run_reaches_it(state, sent, activity):
    integration = make_integration()
    fix = (datetime.now(timezone.utc) + timedelta(minutes=2)).replace(microsecond=0)  # CarTrack's clock fast
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, fix)]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration)
    first_run = events.call_count
    await pull(integration)

    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert progress["fix"] is None  # not counted as read: its last minutes are still to come
    assert events.call_count > first_run


@pytest.mark.asyncio
@respx.mock
async def test_the_cursor_moves_after_each_batch_sent(state, sent, activity):
    integration = make_integration()
    start = minutes_ago(40)
    points = [start + timedelta(seconds=i) for i in range(450)]
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        route_point("ABC123", at) for at in points]))
    sent.side_effect = [{}, {}, RuntimeError("Gundi is down")]

    with pytest.raises(RuntimeError):
        await pull(integration)

    # The first two batches of 200 reached Gundi: the next run carries on after them.
    assert state.cursor(integration, "ABC123") == points[399]


@pytest.mark.asyncio
@respx.mock
async def test_unreadable_points_are_reported_when_the_run_fails(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    garbled = {**event("ABC123", 77, minutes_ago(40)), "event_ts": "not a time"}
    respx.get(EVENTS_URL).mock(side_effect=[events_page([garbled])] + [httpx.Response(500)] * 10)

    with pytest.raises(IntegrationBadResponseError):
        await pull(make_integration())

    assert any("could not be read" in t for t in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("meta", [{}, {"last_page": ""}, {"last_page": None}])
async def test_fleet_events_with_a_full_last_page_and_no_page_count_end_at_an_empty_page(
        state, sent, activity, meta):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    start = minutes_ago(30)
    times = [start + timedelta(seconds=5 * i) for i in range(200)]
    events = respx.get(EVENTS_URL).mock(side_effect=lambda request: httpx.Response(200, json={
        "data": [event("ABC123", 77, at) for at in times] if request.url.params["page"] == "1" else [],
        "meta": meta}))

    await pull(make_integration())

    assert {call.request.url.params["page"] for call in events.calls} == {"1", "2"}
    assert sorted(sent_times(sent)) == times


@pytest.mark.asyncio
@respx.mock
async def test_fleet_events_paging_without_a_page_count_is_capped(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    start = minutes_ago(14)
    # Every page different and none empty: it would go on for good.
    events = respx.get(EVENTS_URL).mock(side_effect=lambda request: httpx.Response(200, json={"data": [
        event("ABC123", 77, start + timedelta(seconds=int(request.url.params["page"])))]}))

    await pull(make_integration(), lookback_minutes=15)  # one window

    # The pages read are sent, and the run carries on rather than fail on this window every run.
    assert events.call_count == handlers.MAX_UNCOUNTED_EVENT_PAGES
    assert len(sent_times(sent)) == handlers.MAX_UNCOUNTED_EVENT_PAGES
    assert len([t for t in activity_warnings(activity) if "no page count" in t]) == 1


@pytest.mark.asyncio
@respx.mock
async def test_fleet_events_from_an_endpoint_that_ignores_the_page_stop_at_the_repeat(state, sent, activity):
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    at = minutes_ago(10)
    events = respx.get(EVENTS_URL).mock(return_value=httpx.Response(200, json={"data": [event("ABC123", 77, at)]}))

    await pull(make_integration(), lookback_minutes=15)

    assert events.call_count == 2 and sent_times(sent) == [at]
    assert not any("no page count" in t for t in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
async def test_check_credentials_is_legacy_when_one_route_fails_and_another_works():
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("GONE", "1"), legacy_vehicle("B", "2")]))
    respx.get(LEGACY_ROUTE_URL).mock(side_effect=lambda request: httpx.Response(404, json={"error": "no such"})
                                     if request.url.params["reg"] == "GONE" else httpx.Response(200, json=[]))

    assert await client.check_credentials(API_ROOT, "user", "key") == ("legacy", 2)


@pytest.mark.asyncio
@respx.mock
async def test_fleet_points_past_the_clock_allowance_are_skipped_and_named(state, sent, activity):
    integration = make_integration()
    now = datetime.now(timezone.utc).replace(microsecond=0)
    slightly_ahead, too_far = now + timedelta(minutes=10), now + timedelta(minutes=20)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("ABC123", 77, slightly_ahead), event("ABC123", 77, too_far)]))

    await pull(integration)

    assert sent_times(sent) == [slightly_ahead]
    warning = next(c.kwargs["event"].payload for c in activity.call_args_list
                   if "in the future" in getattr(c.kwargs["event"].payload, "title", ""))
    assert warning.title.startswith("1 track points")  # counted once, though every window returned it
    assert list(warning.data["registrations"]) == ["ABC123"]


@pytest.mark.asyncio
@respx.mock
async def test_a_batch_never_ends_between_two_positions_at_the_same_time(state, sent, activity):
    integration = make_integration()
    start = minutes_ago(40)
    times = [start + timedelta(seconds=i) for i in range(200)]
    points = [route_point("ABC123", at) for at in times]
    # A second position at the time of the batch's last one, which falls into the next batch.
    points.append({**route_point("ABC123", times[-1]), "o_latitude": -24.9})
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=points))
    sent.side_effect = [{}, RuntimeError("Gundi is down")]

    with pytest.raises(RuntimeError):
        await pull(integration)

    # Not at the shared time, or the next run would skip the position that was not sent.
    assert state.cursor(integration, "ABC123") == times[-2]


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_fix_a_little_ahead_counts_as_read_once_a_run_reaches_it(state, sent, activity, monkeypatch):
    integration = make_integration()
    fix = (datetime.now(timezone.utc) + timedelta(minutes=2)).replace(microsecond=0)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, fix)]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration)
    # A later run, once the fix is FIX_EVENT_GRACE in the past: its windows now reach it.
    monkeypatch.setattr(handlers, "SETTLE_MARGIN", timedelta(minutes=-20))
    await pull(integration)

    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert datetime.fromisoformat(progress["fix"]) == fix


# Review of the fifth PR round

@pytest.mark.asyncio
@respx.mock
async def test_fleet_events_without_a_page_count_are_read_until_an_empty_page(state, sent, activity):
    # CarTrack may serve fewer than the requested 200 per page: a short page is not taken as the last.
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    start = minutes_ago(30)
    times = [start + timedelta(seconds=5 * i) for i in range(250)]
    pages = {"1": times[:100], "2": times[100:200], "3": times[200:]}
    respx.get(EVENTS_URL).mock(side_effect=lambda request: httpx.Response(200, json={
        "data": [event("ABC123", 77, at) for at in pages.get(request.url.params["page"], [])]}))

    await pull(make_integration())

    assert sorted(sent_times(sent)) == times


@pytest.mark.asyncio
@respx.mock
async def test_points_at_zero_zero_are_skipped_as_without_a_position(state, sent, activity):
    good = minutes_ago(3)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[legacy_vehicle("ABC123")]))
    respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[
        {**route_point("ABC123", minutes_ago(5)), "o_latitude": 0, "o_longitude": 0},
        {**route_point("ABC123", minutes_ago(4)), "o_latitude": "0.000000", "o_longitude": "0.000000"},
        route_point("ABC123", good)]))

    await pull(make_integration())

    assert sent_times(sent) == [good]
    assert not any("could not be read" in t for t in activity_warnings(activity))  # not a format change


@pytest.mark.asyncio
@respx.mock
async def test_fleet_events_at_zero_zero_are_skipped_as_without_a_position(state, sent, activity):
    good = minutes_ago(3)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, good)]}))
    respx.get(EVENTS_URL).mock(return_value=events_page([
        event("ABC123", 77, minutes_ago(4), lat=0, lon=0), event("ABC123", 77, good)]))

    await pull(make_integration())

    assert sent_times(sent) == [good]
    assert not any("could not be read" in t for t in activity_warnings(activity))


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("max_time, released", [
    (0, True),        # just past the limit (cancelled, then cleaned up): the lock is still its own
    (-1000, False),   # long past it: a later run may hold the lock by now
])
async def test_the_lock_is_released_only_while_it_cannot_have_expired(state, sent, activity, mocker,
                                                                      max_time, released):
    integration = make_integration()
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[]))
    mocker.patch.object(settings, "MAX_ACTION_EXECUTION_TIME", max_time)

    await pull(integration)

    lock_key = (str(integration.id), "pull_observations", handlers.RUN_LOCK_SOURCE_ID)
    assert (lock_key not in state.values) is released


def set_read_progress(state, integration, registration, checked_through, caught_up):
    state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, registration)] = {
        "checked_through": checked_through.isoformat(), "fix": None, "caught_up": caught_up}


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("caught_up, reread", [(True, handlers.REREAD_ALLOWANCE), (False, timedelta(0))])
async def test_a_fleet_vehicle_still_catching_up_carries_on_where_it_stopped(state, sent, activity,
                                                                            caught_up, reread):
    integration = make_integration()
    read_to = minutes_ago(180)
    set_read_progress(state, integration, "ABC123", read_to, caught_up)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration, lookback_minutes=1440)

    # Re-read from the allowance before the last read only once caught up; otherwise a catch-up
    # that reads no more than the allowance per run would never end.
    assert events.calls[0].request.url.params["start_timestamp"] == local_wall_clock(read_to - reread)


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("caught_up, reread", [(True, handlers.REREAD_ALLOWANCE), (False, timedelta(0))])
async def test_a_legacy_vehicle_still_catching_up_carries_on_where_it_stopped(state, sent, activity,
                                                                             caught_up, reread):
    integration = make_integration()
    read_to = minutes_ago(180)
    set_read_progress(state, integration, "ABC123", read_to, caught_up)
    respx.get(LEGACY_LIST_URL).mock(return_value=httpx.Response(200, json=[
        legacy_vehicle("ABC123", out_event_ts=cartrack_ts(minutes_ago(3)))]))
    route = respx.get(LEGACY_ROUTE_URL).mock(return_value=httpx.Response(200, json=[]))

    await pull(integration, lookback_minutes=1440)

    assert datetime.fromisoformat(route.calls[0].request.url.params["start_ts"]) == read_to - reread


@pytest.mark.asyncio
@respx.mock
async def test_a_run_that_stops_part_way_is_not_caught_up(state, sent, activity):
    integration = make_integration()
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(side_effect=[events_page([])] + [httpx.Response(500)] * 10)

    with pytest.raises(IntegrationBadResponseError):
        await pull(integration, lookback_minutes=1440)  # stops about a day short of the run's end
    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert progress["caught_up"] is False
    stopped_at = datetime.fromisoformat(progress["checked_through"])

    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))
    first_run = events.call_count  # the same route as the first run's
    await pull(integration, lookback_minutes=1440)
    assert events.calls[first_run].request.url.params["start_timestamp"] == local_wall_clock(stopped_at)
    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert progress["caught_up"] is True


@pytest.mark.asyncio
@respx.mock
async def test_a_fleet_fix_whose_event_comes_late_is_still_read(state, sent, activity):
    integration = make_integration()
    fix = minutes_ago(3)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(200, json={"data": [status_item("ABC123", 77, fix)]}))
    # The status shows the fix before its event can be read.
    respx.get(EVENTS_URL).mock(return_value=events_page([]))
    await pull(integration)

    respx.get(EVENTS_URL).mock(return_value=events_page([event("ABC123", 77, fix)]))
    await pull(integration)

    assert sent_times(sent) == [fix]
    progress = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")]
    assert datetime.fromisoformat(progress["fix"]) == fix  # read once the cursor reached it



def read_progress(state, integration, registration):
    saved = state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, registration)]
    return datetime.fromisoformat(saved["checked_through"]), saved["caught_up"]


@pytest.mark.asyncio
@respx.mock
async def test_a_reread_that_stops_before_the_last_read_resumes_there(state, sent, activity):
    # Otherwise a run that cannot get through the re-read before it is stopped would start the same
    # re-read again on every run, and never reach the present.
    integration = make_integration()
    read_to = minutes_ago(120)
    set_read_progress(state, integration, "ABC123", read_to, True)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    respx.get(EVENTS_URL).mock(side_effect=[events_page([])] + [httpx.Response(500)] * 10)

    with pytest.raises(IntegrationBadResponseError):
        await pull(integration, lookback_minutes=1440)
    assert read_progress(state, integration, "ABC123") == (read_to, False)

    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))
    first_run = events.call_count  # the same route as the first run's
    await pull(integration, lookback_minutes=1440)
    assert events.calls[first_run].request.url.params["start_timestamp"] == local_wall_clock(read_to)


@pytest.mark.asyncio
@respx.mock
async def test_a_run_that_fails_near_its_end_keeps_the_reread_allowance(state, sent, activity):
    integration = make_integration()
    set_read_progress(state, integration, "ABC123", minutes_ago(50), True)
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    # Reads from 110 minutes back and fails on its last window, within the allowance of its end.
    respx.get(EVENTS_URL).mock(side_effect=[events_page([])] * 6 + [httpx.Response(500)] * 10)

    with pytest.raises(IntegrationBadResponseError):
        await pull(integration, lookback_minutes=1440)
    stopped_at, caught_up = read_progress(state, integration, "ABC123")
    assert caught_up is True

    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))
    first_run = events.call_count  # the same route as the first run's
    await pull(integration, lookback_minutes=1440)
    assert events.calls[first_run].request.url.params["start_timestamp"] == local_wall_clock(
        stopped_at - handlers.REREAD_ALLOWANCE)


@pytest.mark.asyncio
@respx.mock
async def test_read_progress_saved_before_caught_up_was_kept_counts_as_caught_up(state, sent, activity):
    integration = make_integration()
    read_to = minutes_ago(180)
    state.values[(str(integration.id), handlers.CHECKED_THROUGH_ACTION_ID, "ABC123")] = {
        "checked_through": read_to.isoformat(), "fix": None}
    respx.get(LEGACY_LIST_URL).mock(return_value=ROLE_REJECTION)
    respx.get(STATUS_URL).mock(return_value=httpx.Response(
        200, json={"data": [status_item("ABC123", 77, minutes_ago(3))]}))
    events = respx.get(EVENTS_URL).mock(return_value=events_page([]))

    await pull(integration, lookback_minutes=1440)

    assert events.calls[0].request.url.params["start_timestamp"] == local_wall_clock(
        read_to - handlers.REREAD_ALLOWANCE)


@pytest.mark.asyncio
@pytest.mark.parametrize("earlier", [timedelta(0), timedelta(minutes=30)])
async def test_a_read_that_does_not_pass_the_last_one_keeps_its_progress(state, earlier):
    end_at = minutes_ago(1)
    puller = handlers._ObservationsPuller(integration_id="i", base_url=API_ROOT, username="u", password="p",
                                          end_at=end_at, lookback_limit=end_at - timedelta(days=1))
    previous = handlers.ReadProgress(minutes_ago(120), None, False)

    saved = await puller.save_read_progress("ABC123", previous, previous.checked_through - earlier, None)

    assert saved == previous


def test_type_description_defaults_to_the_portal_text():
    from app import settings

    assert settings.INTEGRATION_TYPE_DESCRIPTION == "Vehicle position, speed, ignition status and odometer readings from Cartrack."
