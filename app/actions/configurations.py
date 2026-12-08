from pydantic import Field, SecretStr

from app.services.utils import GlobalUISchemaOptions
from .core import AuthActionConfiguration, ExecutableActionMixin, PullActionConfiguration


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

    ui_global_options: GlobalUISchemaOptions = GlobalUISchemaOptions(
        order=["username", "password"],
    )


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

    ui_global_options: GlobalUISchemaOptions = GlobalUISchemaOptions(
        order=["run_on_schedule", "lookback_minutes"],
    )
