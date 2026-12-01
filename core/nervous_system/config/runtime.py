"""Validated runtime boundaries for the nervous-system process."""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any, Literal, NoReturn, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_serializer,
    model_validator,
)
from pydantic_core import PydanticCustomError
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from core.nervous_system.contracts.base import ContractModel
from core.nervous_system.contracts.enums import PolicyMode, RuntimeEnvironment


_ENVIRONMENT_NAME = "CYNOLYCUS_ENVIRONMENT"
_MODE_NAME = "CYNOLYCUS_NERVOUS_SYSTEM_MODE"
_DATABASE_URL_NAME = "CYNOLYCUS_DATABASE_URL"
_POOL_SIZE_NAME = "CYNOLYCUS_DB_POOL_SIZE"
_MAX_OVERFLOW_NAME = "CYNOLYCUS_DB_MAX_OVERFLOW"
_OPERATIONAL_ROOT_NAME = "CYNOLYCUS_OPERATIONAL_ROOT"
_JOURNAL_NAME = "CYNOLYCUS_EXECUTION_JOURNAL"
_JOURNAL_BUCKET_NAME = "CYNOLYCUS_EXECUTION_JOURNAL_BUCKET"
_ACCOUNT_ALIAS_NAME = "CYNOLYCUS_ACCOUNT_ALIAS"
_GCP_PROJECT_NAME = "CYNOLYCUS_GCP_PROJECT"
_CLOUD_SQL_INSTANCE_NAME = "CYNOLYCUS_CLOUD_SQL_INSTANCE"
_ALPACA_BASE_URL_NAME = "CYNOLYCUS_ALPACA_BASE_URL"
_ALPACA_ACCOUNT_ID_NAME = "CYNOLYCUS_ALPACA_ACCOUNT_ID"
_SECRET_BINDING_NAME = "CYNOLYCUS_SECRET_BINDING"
_SUBMIT_ENABLED_NAME = "CYNOLYCUS_SUBMIT_ENABLED"
_CONCENTRATION_LIMITS_NAME = "CYNOLYCUS_CONCENTRATION_LIMITS"

# The only endpoints that are paper by construction. Identity is never inferred
# from the account alias: an alias called "paper" pointed at the live endpoint
# would read as correct in every log line we produce.
_PAPER_BASE_URLS = frozenset(
    {"https://paper-api.alpaca.markets", "https://paper-api.alpaca.markets/"}
)

PRODUCTION_LIVE_VETO = "ENV_PRODUCTION_LIVE_DISABLED_MVP"

_REQUIRED_ENV_NAMES = (
    _ENVIRONMENT_NAME,
    _MODE_NAME,
    _DATABASE_URL_NAME,
    _OPERATIONAL_ROOT_NAME,
    _JOURNAL_NAME,
    _ACCOUNT_ALIAS_NAME,
)


def _environment_with_env_file(path: str | os.PathLike = ".env") -> Mapping[str, str]:
    """The process environment, backed by a local ``.env`` for absent names.

    Only the CYNOLYCUS names are taken from the file. Everything else in a
    developer's `.env` -- broker keys, data-vendor tokens -- is read by its own
    owner through its own loader, and pulling all of it into this mapping would
    widen what a misconfiguration here can expose.

    Reuses the broker client's parser rather than adding a dotenv dependency or
    a second dialect of the same file format.
    """

    env_path = Path(path)
    if not env_path.exists():
        return os.environ

    from core.API.Alpaca_API.core.config import _read_env_file

    try:
        file_values = _read_env_file(env_path)
    except OSError:
        # An unreadable .env is not a configuration statement. Fall through to
        # the process environment and let the usual missing-name error name
        # what is absent.
        return os.environ

    merged = {
        key: value
        for key, value in file_values.items()
        if key.startswith("CYNOLYCUS_") and str(value).strip()
    }
    merged.update(os.environ)
    return merged


def state_store_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether anything should write to the nervous-system Postgres at all.

    False when ``CYNOLYCUS_NERVOUS_SYSTEM_MODE`` is ``off`` or unset. Since
    2026-11-30 no module trades through the governed path: Meta was moved back to
    the shared direct path by user decision and the database is kept for later.
    State publishers check this first, so an intentionally absent database is a
    quiet skip and not a daily stream of connection-refused warnings.

    Reads the raw name only, without validating the full settings, so a partial
    configuration still answers the question.
    """

    env = _environment_with_env_file() if environ is None else environ
    raw = str(env.get(_MODE_NAME, "") or "").strip()
    return bool(raw) and _normalise_enum(raw) != PolicyMode.OFF.name


def _missing_environment_error(names: list[str]) -> ValidationError:
    return ValidationError.from_exception_data(
        "NervousSystemSettings",
        [
            {"type": "missing", "loc": (name,), "input": None}
            for name in names
        ],
    )


def _normalise_enum(value: str) -> str:
    return value.strip().replace("-", "_").upper()


def _redact_database_url(value: str) -> str:
    """Render a valid SQLAlchemy URL without its username or password."""

    try:
        parsed_url = make_url(value)
    except (ArgumentError, ValueError):
        return "<redacted database URL>"

    if parsed_url.username is not None:
        parsed_url = parsed_url.set(username="redacted")
    if parsed_url.password is not None:
        parsed_url = parsed_url.set(password="redacted")
    return parsed_url.render_as_string(hide_password=True)


def _sanitize_error_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            _sanitize_error_value(key): _sanitize_error_value(nested)
            for key, nested in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_error_value(nested) for nested in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_error_value(nested) for nested in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(_sanitize_error_value(nested) for nested in value)
    if isinstance(value, BaseException):
        return ValueError(_sanitize_error_text(str(value)))
    if isinstance(value, str) and value.lower().startswith(
        ("postgresql+psycopg://", "postgresql://")
    ):
        return _redact_database_url(value)
    return value


def _sanitize_error_text(value: str) -> str:
    if value.lower().startswith(("postgresql+psycopg://", "postgresql://")):
        return _redact_database_url(value)
    return value


def _contains_database_url(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(
            _contains_database_url(key) or _contains_database_url(nested)
            for key, nested in value.items()
        )
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_contains_database_url(nested) for nested in value)
    if isinstance(value, BaseException):
        return _contains_database_url(str(value))
    return isinstance(value, str) and value.lower().startswith(
        ("postgresql+psycopg://", "postgresql://")
    )


def _reconstruction_error_type(
    title: str,
    detail: Mapping[str, Any],
) -> Any:
    try:
        ValidationError.from_exception_data(
            title,
            [dict(detail)],
        )
    except KeyError:
        context = detail.get("ctx")
        return PydanticCustomError(
            str(detail["type"]),
            str(detail["msg"]),
            context if isinstance(context, Mapping) else None,
        )
    return detail["type"]


def _sanitize_validation_error(error: ValidationError) -> ValidationError:
    details = error.errors(include_context=True, include_url=False)
    if not any(
        _contains_database_url(detail.get("input"))
        or _contains_database_url(detail.get("ctx"))
        for detail in details
    ):
        return error

    line_errors: list[dict[str, Any]] = []
    for detail in details:
        sanitized: dict[str, Any] = {
            "type": _reconstruction_error_type(error.title, detail),
            "loc": detail["loc"],
            "input": _sanitize_error_value(detail.get("input")),
        }
        if "ctx" in detail:
            sanitized["ctx"] = _sanitize_error_value(detail["ctx"])
        line_errors.append(sanitized)
    return ValidationError.from_exception_data(error.title, line_errors)


def _raise_sanitized_validation_error(error: ValidationError) -> NoReturn:
    raise _sanitize_validation_error(error) from None


class NervousSystemSettings(ContractModel):
    """Immutable, validated configuration for one nervous-system process."""

    model_config = ConfigDict(hide_input_in_errors=True)

    environment: RuntimeEnvironment
    policy_mode: PolicyMode
    database_url: str = Field(repr=False)
    db_pool_size: int = Field(default=5, gt=0)
    db_max_overflow: int = Field(default=5, gt=0)
    operational_root: Path
    journal_backend: Literal["local", "gcs"]
    gcs_bucket: str | None = None
    account_alias: str
    gcp_project: str | None = None
    cloud_sql_instance: str | None = None
    alpaca_base_url: str | None = None
    alpaca_account_id: str | None = None
    # A reference to a secret, never the secret. The binding is safe to print;
    # what it points at never enters this process's configuration at all.
    secret_binding: str | None = None
    submit_enabled: bool = False
    # Concentration gating (symbol/sector/theme/factor notional) is opt-in and
    # OFF by default. The limits have existed in PortfolioConfig since Task 16
    # but reached no veto, so switching them to enforce changes live behaviour:
    # names that used to fill will be refused.
    #
    #   off      (default) the gate is not evaluated at all
    #   observe  evaluated and RECORDED, never blocking -- this is the dry run
    #   enforce  a hard veto
    #
    # `observe` exists because PolicyMode.SHADOW cannot serve as one: shadow
    # selects the sizing basis and hard vetoes bind in every mode, so it
    # answers "what would this refuse?" only by actually refusing it.
    concentration_limits_mode: Literal["off", "observe", "enforce"] = "off"

    @property
    def concentration_limits_enabled(self) -> bool:
        """True when the gate is evaluated at all (observe or enforce)."""

        return self.concentration_limits_mode in ("observe", "enforce")

    @property
    def concentration_observe_only(self) -> bool:
        return self.concentration_limits_mode == "observe"

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as error:
            _raise_sanitized_validation_error(error)

    @classmethod
    def model_validate(cls, obj: Any, **kwargs: Any) -> Self:
        try:
            return super().model_validate(obj, **kwargs)
        except ValidationError as error:
            _raise_sanitized_validation_error(error)

    @classmethod
    def model_validate_strings(cls, obj: Any, **kwargs: Any) -> Self:
        try:
            return super().model_validate_strings(obj, **kwargs)
        except ValidationError as error:
            _raise_sanitized_validation_error(error)

    @field_serializer("database_url")
    def serialize_database_url(self, value: str) -> str:
        """Keep public model dumps safe while retaining the raw field internally."""

        return _redact_database_url(value)

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Revalidate updates without round-tripping the redacted URL."""

        if update is None:
            return super().model_copy(deep=deep)

        payload = {
            field_name: getattr(self, field_name)
            for field_name in type(self).model_fields
        }
        payload.update(update)
        validated = type(self).model_validate(payload, by_alias=False, by_name=True)
        normalized_update = {
            field_name: getattr(validated, field_name) for field_name in update
        }
        return BaseModel.model_copy(self, update=normalized_update, deep=deep)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
    ) -> Self:
        """Build settings from exactly the documented CYNOLYCUS variables.

        With no argument the process environment is read, falling back to a
        local ``.env`` for any name it does not define. The process environment
        always wins: Cloud Run and systemd inject the real configuration, and a
        file that happens to be in the image must never override a deployment.
        `.env` is a development convenience underneath that, and `.env.example`
        documents these names precisely because it is where they belong locally.

        Passing a mapping means "use exactly this" and reads no file, so a
        caller supplying its own configuration cannot silently absorb one.
        """

        source: Mapping[str, str] = (
            _environment_with_env_file() if environ is None else environ
        )
        missing = [
            name
            for name in _REQUIRED_ENV_NAMES
            if name not in source or not str(source[name]).strip()
        ]
        if missing:
            raise _missing_environment_error(missing)

        data: dict[str, object] = {
            "environment": _normalise_enum(
                str(source[_ENVIRONMENT_NAME])
            ),
            "policy_mode": _normalise_enum(
                str(source[_MODE_NAME])
            ),
            "database_url": str(source[_DATABASE_URL_NAME]).strip(),
            "operational_root": str(source[_OPERATIONAL_ROOT_NAME]).strip(),
            "journal_backend": str(source[_JOURNAL_NAME]).strip().lower(),
            "account_alias": str(source[_ACCOUNT_ALIAS_NAME]).strip().lower(),
        }

        if _POOL_SIZE_NAME in source:
            data["db_pool_size"] = source[_POOL_SIZE_NAME]
        if _MAX_OVERFLOW_NAME in source:
            data["db_max_overflow"] = source[_MAX_OVERFLOW_NAME]

        if _JOURNAL_BUCKET_NAME in source:
            bucket = str(source[_JOURNAL_BUCKET_NAME]).strip()
            data["gcs_bucket"] = bucket or None

        for key, name in (
            ("gcp_project", _GCP_PROJECT_NAME),
            ("cloud_sql_instance", _CLOUD_SQL_INSTANCE_NAME),
            ("alpaca_base_url", _ALPACA_BASE_URL_NAME),
            ("alpaca_account_id", _ALPACA_ACCOUNT_ID_NAME),
            ("secret_binding", _SECRET_BINDING_NAME),
        ):
            if name in source:
                value = str(source[name]).strip()
                data[key] = value or None

        # Fuzzy values resolve to off. A typo in a deployment variable must
        # fail closed rather than quietly authorise submission.
        data["submit_enabled"] = (
            str(source.get(_SUBMIT_ENABLED_NAME, "")).strip().lower() == "true"
        )
        # Fail-closed: an unrecognised value resolves to "off" rather than to
        # a gate that can refuse entries. "true" is accepted as "enforce" so an
        # environment set before the three-way mode existed keeps its meaning.
        raw_mode = str(source.get(_CONCENTRATION_LIMITS_NAME, "")).strip().lower()
        data["concentration_limits_mode"] = {
            "enforce": "enforce",
            "true": "enforce",
            "observe": "observe",
        }.get(raw_mode, "off")

        return cls.model_validate(data)

    def execution_veto(self) -> str | None:
        """The stable code returned instead of executing, or None."""

        if self.environment is RuntimeEnvironment.PRODUCTION_LIVE:
            return PRODUCTION_LIVE_VETO
        return None

    def health_summary(self) -> dict[str, object]:
        """What health may say about this configuration.

        Deliberately specific: redaction that removes the useful part gets
        bypassed by someone printing the raw settings instead. The Cloud SQL
        instance name and the secret *binding* are both safe — neither is a
        credential — while the DSN never appears in any form.
        """

        return {
            "environment": self.environment.value,
            "policy_mode": self.policy_mode.value,
            "account_alias": self.account_alias,
            "journal_backend": self.journal_backend,
            "gcs_bucket": self.gcs_bucket,
            "gcp_project": self.gcp_project,
            "cloud_sql_instance": self.cloud_sql_instance,
            "alpaca_base_url": self.alpaca_base_url,
            "alpaca_account_id": self.alpaca_account_id,
            "secret_binding": self.secret_binding,
            "submit_enabled": self.submit_enabled,
            "concentration_limits_mode": self.concentration_limits_mode,
            "execution_veto": self.execution_veto(),
        }

    @model_validator(mode="after")
    def validate_boundary(self) -> Self:
        try:
            parsed_url = make_url(self.database_url)
        except (ArgumentError, ValueError) as exc:
            raise ValueError(
                "database_url must use postgresql+psycopg and include a database name"
            ) from exc

        # Two shapes are legitimate. Cloud Run reaches Cloud SQL over a Unix
        # socket, where the host is a directory and the database name is the
        # path; the scheduler VM cannot lift into Cloud Run and reaches the
        # same instance over private-IP TCP. Accepting only one would be a
        # rewrite the first time the other is needed.
        if parsed_url.drivername != "postgresql+psycopg" or not parsed_url.database:
            raise ValueError(
                "database_url must use postgresql+psycopg and include a database name"
            )
        if not self.account_alias.strip():
            raise ValueError("account_alias must not be blank")
        if (
            self.environment is RuntimeEnvironment.QA_PAPER
            and self.account_alias.lower() != "paper"
        ):
            raise ValueError("QA_PAPER requires the paper account alias")
        if (
            self.environment is RuntimeEnvironment.QA_PAPER
            and self.journal_backend != "gcs"
        ):
            # A local journal on ephemeral Cloud Run storage is no journal.
            raise ValueError("QA_PAPER requires the durable GCS journal")
        if self.environment is RuntimeEnvironment.QA_PAPER:
            if not (self.cloud_sql_instance or "").strip():
                raise ValueError("QA_PAPER requires a Cloud SQL instance name")
            if (self.alpaca_base_url or "").strip() not in _PAPER_BASE_URLS:
                raise ValueError(
                    "QA_PAPER requires the explicit Alpaca paper base URL"
                )
            if not (self.alpaca_account_id or "").strip():
                raise ValueError("QA_PAPER requires an explicit account identity")
            if not (self.secret_binding or "").strip():
                raise ValueError("QA_PAPER requires a Secret Manager binding")
        if self.environment is RuntimeEnvironment.PRODUCTION_LIVE:
            # Parseable for read-only inspection and reconciliation, never
            # executable. Refusing to parse would mean the only way to inspect
            # a live account's history is to disable the guard itself.
            object.__setattr__(self, "submit_enabled", False)
        if self.journal_backend == "gcs" and not self.gcs_bucket:
            raise ValueError(
                "gcs journal requires CYNOLYCUS_EXECUTION_JOURNAL_BUCKET"
            )
        return self
