from typing import Optional

from pydantic import AnyHttpUrl, Field, SecretStr, validator

from app.services.utils import GlobalUISchemaOptions
from .core import AuthActionConfiguration, ExecutableActionMixin, PullActionConfiguration

# Without a subject type, EarthRanger makes new subjects rangers; CarTrack tracks vehicles.
DEFAULT_SUBJECT_TYPE = "truck"


class AuthenticateConfig(AuthActionConfiguration, ExecutableActionMixin):
    username: str = Field(
        ...,
        title="Login",
        example="ABCD00001",
        description="The CarTrack account login (API username).",
    )
    password: SecretStr = Field(
        ...,
        title="Password / API Key",
        description="The password or API key for the CarTrack account.",
        format="password",
    )
    connection_url: Optional[AnyHttpUrl] = Field(
        None,
        title="Connection URL",
        example="https://fleetapi-za.cartrack.com/rest",
        description=(
            "The CarTrack API root for the account's region (https only), e.g. https://fleetapi-za.cartrack.com/rest. "
            "Leave empty to use the integration's base URL."
        ),
    )

    ui_global_options: GlobalUISchemaOptions = GlobalUISchemaOptions(
        order=["connection_url", "username", "password"],
    )

    @validator("connection_url", pre=True)
    def blank_connection_url_is_unset(cls, value):
        # Forms save a cleared field as "" rather than null: treat it as left empty,
        # so the integration's base URL is used instead of failing validation.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @validator("connection_url")
    def connection_url_uses_https(cls, value):
        # Every request carries the login and API key as HTTP Basic auth, readable by anyone on the
        # path over plain http (a redirect to https comes too late: the header is already sent).
        if value is not None and value.scheme != "https":
            raise ValueError("the Connection URL must start with https://")
        return value

    @validator("connection_url")
    def connection_url_is_an_api_root(cls, value):
        # Endpoint paths are appended to it, so a query string or fragment would end up in front of them.
        if value is not None and (value.query or value.fragment):
            raise ValueError("the Connection URL must be the API root, without a ?query or #fragment")
        return value


class PullObservationsConfig(PullActionConfiguration):
    lookback_minutes: int = Field(
        45,
        title="Lookback (minutes)",
        ge=5,
        le=1440,
        description=(
            "How far back to fetch vehicle positions. Each run continues from the last position it "
            "received for a vehicle, but never looks back further than this."
        ),
    )
    subject_type: str = Field(
        DEFAULT_SUBJECT_TYPE,
        title="Subject type",
        description=(
            "The EarthRanger subject type given to vehicles seen for the first time, for example car "
            "or truck. Defaults to truck. Vehicles already in EarthRanger keep their type."
        ),
    )

    ui_global_options: GlobalUISchemaOptions = GlobalUISchemaOptions(
        order=["run_on_schedule", "lookback_minutes", "subject_type"],
    )

    @validator("subject_type", pre=True)
    def _blank_subject_type_is_the_default(cls, value):
        if isinstance(value, str):
            value = value.strip()
        return value or DEFAULT_SUBJECT_TYPE
