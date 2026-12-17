"""Per-user day and month quotas on the features that cost money (ADR-0014).

The same file lives in data-ingestion and data-provision-api; keep them equal.

A tier gives every feature a day and a month limit. Tiers are configuration
(`USAGE_TIERS`, written by Terraform), so changing a limit needs no deploy. One
DynamoDB table holds, per `user_id`, these records:

- `day#2026-12-17` and `month#2026-12`: one counter per feature, expired by TTL;
- `tier`: the user's tier name. No record means DEFAULT_TIER.

`consume` counts an attempt before any money is spent, with conditional updates,
so parallel requests cannot overshoot a limit. Nothing is refunded: a failed
attempt can still have cost money, and a retry loop is what the limits are for.

Fail closed: if the table cannot be read or written the caller gets
`QuotaUnavailableError` (a 503), never a free pass.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field, TypeAdapter

logger = logging.getLogger(__name__)

DEFAULT_TIER = "free"
TIER_RECORD = "tier"
DAY_RECORD_TTL = timedelta(days=40)
MONTH_RECORD_TTL = timedelta(days=400)

Feature = Literal["memories", "audio_seconds", "podcasts"]
Refusal = Literal["quota_day", "quota_month", "not_in_plan"]


class Limit(BaseModel):
    day: int = Field(ge=0)
    month: int = Field(ge=0)


class Tier(BaseModel):
    """Every feature is required: a missing limit must not mean "unlimited".

    Unknown features are ignored, so Terraform can add one before the code that
    reads it is deployed.
    """

    memories: Limit
    audio_seconds: Limit
    podcasts: Limit

    def limit(self, feature: Feature) -> Limit:
        return getattr(self, feature)


_TIERS = TypeAdapter(dict[str, Tier])


def parse_tiers(raw: str) -> dict[str, Tier]:
    """Parse USAGE_TIERS; raises ValueError so bad configuration stops startup."""
    tiers = _TIERS.validate_json(raw)
    if DEFAULT_TIER not in tiers:
        raise ValueError(f"USAGE_TIERS must define the {DEFAULT_TIER!r} tier")
    return tiers


class QuotaExceededError(Exception):
    """The user has no quota left; `code` is the API's error detail."""

    def __init__(self, feature: str, refusal: Refusal) -> None:
        self.code = f"{feature}_{refusal}"
        super().__init__(self.code)


class QuotaUnavailableError(Exception):
    """The usage table could not be read or written. Never treated as allowed."""


class UsageQuota:
    def __init__(
        self,
        *,
        table: str,
        tiers: Mapping[str, Tier],
        client: Any,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._table = table
        self._tiers = tiers
        self._client = client
        self._clock = clock

    def consume(self, user_id: str, amounts: Mapping[Feature, int]) -> None:
        """Count `amounts` against the user's day and month, or raise.

        All features are counted together or not at all within one period. The
        day goes first: a client looping against a spent day is stopped there
        and does not eat into its month.
        """
        tier = self._tier_of(user_id)
        for feature, amount in amounts.items():
            limit = tier.limit(feature)
            if limit.day == 0 or limit.month == 0:
                raise QuotaExceededError(feature, "not_in_plan")
            if amount > limit.day:
                raise QuotaExceededError(feature, "quota_day")
            if amount > limit.month:
                raise QuotaExceededError(feature, "quota_month")

        now = self._clock()
        self._add(
            user_id,
            f"day#{now:%Y-%m-%d}",
            now + DAY_RECORD_TTL,
            amounts,
            {feature: tier.limit(feature).day for feature in amounts},
            "quota_day",
        )
        self._add(
            user_id,
            f"month#{now:%Y-%m}",
            now + MONTH_RECORD_TTL,
            amounts,
            {feature: tier.limit(feature).month for feature in amounts},
            "quota_month",
        )

    def _tier_of(self, user_id: str) -> Tier:
        try:
            response = self._client.get_item(
                TableName=self._table, Key=_key(user_id, TIER_RECORD), ConsistentRead=True
            )
        except Exception as exc:
            raise QuotaUnavailableError("could not read the user's tier") from exc
        item = response.get("Item")
        if item is None:
            return self._tiers[DEFAULT_TIER]
        name = item.get("tier", {}).get("S")
        if name not in self._tiers:
            logger.error("usage_tier_unknown user_id=%s tier=%r", user_id, name)
            return self._tiers[DEFAULT_TIER]
        return self._tiers[name]

    def _add(
        self,
        user_id: str,
        record: str,
        expires_at: datetime,
        amounts: Mapping[Feature, int],
        limits: Mapping[Feature, int],
        refusal: Refusal,
    ) -> None:
        names = {f"#{feature}": feature for feature in amounts}
        values = {":expires_at": {"N": str(int(expires_at.timestamp()))}}
        for feature, amount in amounts.items():
            values[f":{feature}"] = {"N": str(amount)}
            values[f":{feature}_room"] = {"N": str(limits[feature] - amount)}
        try:
            self._client.update_item(
                TableName=self._table,
                Key=_key(user_id, record),
                UpdateExpression="SET expires_at = :expires_at ADD "
                + ", ".join(f"#{feature} :{feature}" for feature in amounts),
                ConditionExpression=" AND ".join(
                    f"(attribute_not_exists(#{feature}) OR #{feature} <= :{feature}_room)"
                    for feature in amounts
                ),
                ExpressionAttributeNames=names,
                ExpressionAttributeValues=values,
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
        except Exception as exc:
            response = getattr(exc, "response", None) or {}
            if response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                raise QuotaUnavailableError("could not count the attempt") from exc
            feature = _spent_feature(response.get("Item") or {}, amounts, limits)
            raise QuotaExceededError(feature, refusal) from exc


def _key(user_id: str, record: str) -> dict[str, dict[str, str]]:
    return {"user_id": {"S": user_id}, "record": {"S": record}}


def _spent_feature(
    item: Mapping[str, Any], amounts: Mapping[Feature, int], limits: Mapping[Feature, int]
) -> str:
    """Which feature the refused update would have taken over its limit."""
    for feature, amount in amounts.items():
        if int(item.get(feature, {}).get("N", "0")) + amount > limits[feature]:
            return feature
    return next(iter(amounts))
