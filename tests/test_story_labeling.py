"""The post-ingest topic-run trigger names the user whose topics to rebuild."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from app.config import Settings
from app.schemas import IngestMetadata
from app.story_labeling import StoryLabelingTriggerClient

USER_ID = "3f1c2a9e-6b7d-4e1a-9c2f-0d5e8b7a6c41"
RESULT = {
    "status": "completed",
    "points_read": 3,
    "points_clustered": 3,
    "clusters_found": 1,
    "noise_points": 0,
    "points_updated": 4,
}


@pytest.mark.asyncio
async def test_the_trigger_carries_the_owners_user_id() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=RESULT)

    settings = Settings(
        _env_file=None,
        story_labeling_enabled=True,
        story_labeling_api_base_url="http://labeling.test",
    )
    http = httpx.AsyncClient(
        base_url="http://labeling.test", transport=httpx.MockTransport(handler)
    )
    trigger = StoryLabelingTriggerClient(settings, client=http)

    result = await trigger.trigger_cluster_labels(
        metadata=IngestMetadata(
            input_id="input-1",
            user_id=USER_ID,
            timestamp=datetime(2026, 11, 29, tzinfo=UTC),
        ),
        source="text",
    )
    await http.aclose()

    assert result.status == "completed"
    assert seen[0].url.path == "/cluster-labels"
    assert seen[0].headers["x-ingest-user-id"] == USER_ID
    assert seen[0].headers["x-ingest-input-id"] == "input-1"
