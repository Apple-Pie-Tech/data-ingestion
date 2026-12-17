"""Per-user quotas (ADR-0014). The same file is in data-ingestion and data-provision-api."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import pytest

from app.usage_quota import (
    QuotaExceededError,
    QuotaUnavailableError,
    UsageQuota,
    parse_tiers,
)

USER = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
OTHER = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"
NOON = datetime(2026, 12, 17, 12, tzinfo=UTC)


def tier(memories=(3, 5), audio_seconds=(100, 1000), podcasts=(1, 2)) -> dict[str, Any]:
    return {
        name: {"day": day, "month": month}
        for name, (day, month) in {
            "memories": memories,
            "audio_seconds": audio_seconds,
            "podcasts": podcasts,
        }.items()
    }


class AwsError(Exception):
    def __init__(self, code: str, item: dict[str, Any] | None = None) -> None:
        super().__init__(code)
        self.response: dict[str, Any] = {"Error": {"Code": code}}
        if item is not None:
            self.response["Item"] = item


class FakeDynamo:
    """Applies the update as DynamoDB does: condition and write in one atomic step."""

    def __init__(self, *, error: Exception | None = None) -> None:
        self.items: dict[tuple[str, str], dict[str, Any]] = {}
        self.error = error
        self._lock = threading.Lock()

    def get_item(self, **kwargs: Any) -> dict[str, Any]:
        if self.error:
            raise self.error
        item = self.items.get(self._key(kwargs))
        return {"Item": item} if item else {}

    def update_item(self, **kwargs: Any) -> dict[str, Any]:
        if self.error:
            raise self.error
        values = kwargs["ExpressionAttributeValues"]
        features = list(kwargs["ExpressionAttributeNames"].values())
        with self._lock:
            item = self.items.get(self._key(kwargs), {})
            for feature in features:
                assert f"#{feature} <= :{feature}_room" in kwargs["ConditionExpression"]
                room = int(values[f":{feature}_room"]["N"])
                if feature in item and int(item[feature]["N"]) > room:
                    raise AwsError("ConditionalCheckFailedException", item)
            added = {
                feature: {
                    "N": str(
                        int(item.get(feature, {}).get("N", "0")) + int(values[f":{feature}"]["N"])
                    )
                }
                for feature in features
            }
            self.items[self._key(kwargs)] = {
                **item,
                **added,
                "expires_at": values[":expires_at"],
            }
        return {}

    def count(self, record: str, feature: str, user: str = USER) -> int:
        return int(self.items.get((user, record), {}).get(feature, {}).get("N", "0"))

    @staticmethod
    def _key(kwargs: dict[str, Any]) -> tuple[str, str]:
        return kwargs["Key"]["user_id"]["S"], kwargs["Key"]["record"]["S"]


class Clock:
    def __init__(self) -> None:
        self.now = NOON

    def __call__(self) -> datetime:
        return self.now


def make(dynamo: FakeDynamo, clock: Clock | None = None, **tiers: Any) -> UsageQuota:
    configured = {"free": tier(), **tiers}
    return UsageQuota(
        table="usage",
        tiers=parse_tiers(json.dumps(configured)),
        client=dynamo,
        clock=clock or Clock(),
    )


def refused(quota: UsageQuota, amounts: dict[str, int], user: str = USER) -> str:
    with pytest.raises(QuotaExceededError) as caught:
        quota.consume(user, amounts)
    return caught.value.code


def test_the_limit_itself_is_allowed_and_one_more_is_refused() -> None:
    dynamo = FakeDynamo()
    quota = make(dynamo)

    for _ in range(3):
        quota.consume(USER, {"memories": 1})

    assert refused(quota, {"memories": 1}) == "memories_quota_day"
    assert dynamo.count("day#2026-12-17", "memories") == 3


def test_a_spent_day_does_not_eat_into_the_month() -> None:
    dynamo = FakeDynamo()
    quota = make(dynamo)
    for _ in range(3):
        quota.consume(USER, {"memories": 1})

    for _ in range(10):
        refused(quota, {"memories": 1})

    assert dynamo.count("month#2026-12", "memories") == 3


def test_a_new_day_resets_the_day_but_not_the_month() -> None:
    clock = Clock()
    quota = make(FakeDynamo(), clock)
    for _ in range(3):
        quota.consume(USER, {"memories": 1})

    clock.now = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
    quota.consume(USER, {"memories": 1})
    quota.consume(USER, {"memories": 1})
    assert refused(quota, {"memories": 1}) == "memories_quota_month"

    clock.now = datetime(2027, 1, 1, 0, 0, tzinfo=UTC)
    quota.consume(USER, {"memories": 1})


def test_the_spent_feature_is_named_and_nothing_else_is_counted() -> None:
    dynamo = FakeDynamo()
    quota = make(dynamo)
    quota.consume(USER, {"memories": 1, "audio_seconds": 90})

    assert refused(quota, {"memories": 1, "audio_seconds": 11}) == "audio_seconds_quota_day"
    assert dynamo.count("day#2026-12-17", "memories") == 1
    quota.consume(USER, {"memories": 1, "audio_seconds": 10})


def test_one_request_larger_than_the_whole_limit_writes_nothing() -> None:
    dynamo = FakeDynamo()

    assert refused(make(dynamo), {"audio_seconds": 101}) == "audio_seconds_quota_day"
    assert dynamo.items == {}


def test_zero_switches_a_feature_off() -> None:
    dynamo = FakeDynamo()
    dynamo.items[(USER, "tier")] = {"tier": {"S": "basic"}}

    quota = make(dynamo, basic=tier(podcasts=(0, 0)))

    assert refused(quota, {"podcasts": 1}) == "podcasts_not_in_plan"


def test_users_do_not_share_a_quota() -> None:
    quota = make(FakeDynamo())
    quota.consume(USER, {"podcasts": 1})
    refused(quota, {"podcasts": 1})

    quota.consume(OTHER, {"podcasts": 1})


def test_a_tier_record_changes_the_limits_of_that_user_only() -> None:
    dynamo = FakeDynamo()
    dynamo.items[(USER, "tier")] = {"tier": {"S": "plus"}}
    quota = make(dynamo, plus=tier(podcasts=(2, 2)))

    quota.consume(USER, {"podcasts": 1})
    quota.consume(USER, {"podcasts": 1})
    quota.consume(OTHER, {"podcasts": 1})
    assert refused(quota, {"podcasts": 1}, OTHER) == "podcasts_quota_day"


def test_an_unknown_tier_falls_back_to_free_and_is_logged(caplog) -> None:
    dynamo = FakeDynamo()
    dynamo.items[(USER, "tier")] = {"tier": {"S": "gone"}}
    quota = make(dynamo)

    quota.consume(USER, {"podcasts": 1})

    assert refused(quota, {"podcasts": 1}) == "podcasts_quota_day"
    assert "usage_tier_unknown" in caplog.text


def test_parallel_requests_cannot_overshoot_the_limit() -> None:
    dynamo = FakeDynamo()
    quota = make(dynamo)

    def attempt(_: int) -> bool:
        try:
            quota.consume(USER, {"memories": 1})
        except QuotaExceededError:
            return False
        return True

    with ThreadPoolExecutor(8) as pool:
        allowed = sum(pool.map(attempt, range(40)))

    assert allowed == 3
    assert dynamo.count("day#2026-12-17", "memories") == 3


def test_counters_expire() -> None:
    dynamo = FakeDynamo()
    make(dynamo).consume(USER, {"memories": 1})

    day = int(dynamo.items[(USER, "day#2026-12-17")]["expires_at"]["N"])
    month = int(dynamo.items[(USER, "month#2026-12")]["expires_at"]["N"])
    assert day == int(datetime(2027, 1, 26, 12, tzinfo=UTC).timestamp())
    assert month > day


@pytest.mark.parametrize("error", [AwsError("AccessDeniedException"), TimeoutError("slow")])
def test_an_unreachable_table_is_unavailable_not_a_pass(error: Exception) -> None:
    with pytest.raises(QuotaUnavailableError):
        make(FakeDynamo(error=error)).consume(USER, {"memories": 1})


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "{}",
        "not json",
        json.dumps({"plus": tier()}),
        json.dumps({"free": {"memories": {"day": 1, "month": 1}}}),
        json.dumps({"free": tier(podcasts=(-1, 1))}),
    ],
)
def test_bad_tier_configuration_is_refused(raw: str) -> None:
    with pytest.raises(ValueError):
        parse_tiers(raw)
