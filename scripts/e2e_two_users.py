"""Two-user isolation test against a deployed stack (PRD per-user-knowledge-graph).

Proves through the real APIs and real storage that two users cannot see or
change each other's data. Cases (PRD "Testing Decisions"):

  0. (with --reset) a brand-new user's map is empty with no error and has no
     index; their first recording creates it.
  1. Two users ingest distinct text, and the test waits for their topic runs.
  2. Each user's /universe contains only their own points and topics.
  3. Each user's /podcasts lists only their own podcasts, and fetching the
     other's podcast id returns 404.
  4. Signed-out /universe and /podcasts return 401.
  5. A user with no recordings gets an empty map.
  +  Running topics for user A leaves user B's index byte-for-byte unchanged.
  +  Every read carries Cache-Control: private, no-store.

Case 6 (two quick recordings both appear, queue coalescing) belongs to issue 04.

Needs:
  * AWS credentials for the stack's account (eval "$(aws configure
    export-credentials --format env)"): the test reads the users' indexes
    directly to check ownership and byte equality, reads the API keys from
    Secrets Manager, signs the operator call to story-labeling, and reads
    story-labeling's log group for case 6.
  * ~/.config/applepie/test-users.env (TEST_USER_{1,2,3}_EMAIL/_PASSWORD).
  * SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY (the UI's public values).

Run from the data-ingestion checkout:

  uv run --frozen python scripts/e2e_two_users.py --stack dev [--reset]

--reset deletes the three test users' indexes first (their own test data
only), so case 0 can observe a first recording. It never touches any other
index. Credentials and tokens are never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.request_signing import SigV4Auth  # noqa: E402
from app.user_index import index_name  # noqa: E402

REGION = "us-east-1"
ACCOUNT = "950165721765"
STACKS = {
    "dev": {
        "ingest": "https://3eg2cel6bte5nbyntelv2g7qxq0pqfnl.lambda-url.us-east-1.on.aws",
        "provision": "https://rfbhkcq7a7bgc5shoadvgtrvgi0zhrpg.lambda-url.us-east-1.on.aws",
        "labeling": "https://kgyyu2jpvb57ip4vwkxw526ana0xrsbq.lambda-url.us-east-1.on.aws",
    },
}
USERS_FILE = Path.home() / ".config/applepie/test-users.env"
NO_STORE = "private, no-store"

# Distinct, recognisable memories per user. Ten recordings each: the clusterer
# needs only CLUSTER_MIN_SIZE (3) chunks, but ten give each user's map room for
# more than one named topic (B's memories span two subjects).
TOPICS = {
    "A": [
        "baking sourdough bread with my grandmother on Sunday mornings",
        "the vegetable garden behind our first house and its tomatoes",
        "learning to make fresh pasta by hand in a small Italian kitchen",
        "a summer of pickling cucumbers and cabbage in big glass jars",
        "my father's barbecue recipes and the smoke over the backyard",
        "the bakery on the corner that sold warm cinnamon rolls at dawn",
        "picking apples in the orchard and making pies all afternoon",
        "the first dinner party I cooked for friends, a disaster of soup",
        "harvesting herbs from the windowsill for a family stew",
        "my mother teaching me to fold dumplings for the new year",
    ],
    "B": [
        "watching the Perseid meteor shower from a dark mountain field",
        "building my first telescope from a kit with my uncle",
        "sailing a small dinghy across the bay in a sudden squall",
        "the night we saw Saturn's rings through the observatory dome",
        "navigating by the stars on a long overnight crossing",
        "learning knots and rigging on an old wooden schooner",
        "a solar eclipse that turned the afternoon cold and silent",
        "racing sailboats at the harbour regatta every August",
        "mapping the constellations with a red torch and a notebook",
        "the lighthouse keeper who told us stories about storms at sea",
    ],
}


@dataclass(frozen=True)
class User:
    label: str
    email: str
    user_id: str
    token: str

    @property
    def index(self) -> str:
        return index_name(self.user_id)

    def headers(self, **extra: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}", **extra}


class Check:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def __call__(self, condition: bool, message: str) -> None:
        print(("PASS " if condition else "FAIL ") + message, flush=True)
        if not condition:
            self.failures.append(message)


def load_users_file() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in USERS_FILE.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip("'\"")
    return values


def sign_in(http: httpx.Client, email: str, password: str, label: str) -> User:
    url = os.environ["SUPABASE_URL"].rstrip("/") + "/auth/v1/token?grant_type=password"
    response = http.post(
        url,
        headers={"apikey": os.environ["SUPABASE_PUBLISHABLE_KEY"]},
        json={"email": email, "password": password},
    )
    if response.status_code != 200:
        raise SystemExit(
            f"sign-in failed for test user {label}: HTTP {response.status_code} "
            f"{response.json().get('error_code') or response.json().get('error')}"
        )
    payload = response.json()
    return User(label, email, payload["user"]["id"], payload["access_token"])


def secret(name: str) -> str:
    client = boto3.client("secretsmanager", region_name=REGION)
    return client.get_secret_value(SecretId=name)["SecretString"].strip()


def bucket(stack: str) -> str:
    return f"applepie-{stack}-vectors-{ACCOUNT}"


def index_exists(s3v: Any, vector_bucket: str, index: str) -> bool:
    try:
        s3v.get_index(vectorBucketName=vector_bucket, indexName=index)
        return True
    except s3v.exceptions.NotFoundException:
        return False


def snapshot(s3v: Any, vector_bucket: str, index: str) -> dict[str, Any]:
    """Every vector in the index with its data and metadata, keyed by key."""
    vectors: dict[str, Any] = {}
    kwargs: dict[str, Any] = {
        "vectorBucketName": vector_bucket,
        "indexName": index,
        "returnData": True,
        "returnMetadata": True,
        "maxResults": 1000,
    }
    while True:
        try:
            page = s3v.list_vectors(**kwargs)
        except s3v.exceptions.NotFoundException:
            return {}
        for record in page.get("vectors", []):
            vectors[record["key"]] = {
                "data": record.get("data"),
                "metadata": record.get("metadata"),
            }
        token = page.get("nextToken")
        if not token:
            return vectors
        kwargs["nextToken"] = token


def digest(vectors: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(vectors, sort_keys=True).encode()).hexdigest()


def ingest(http: httpx.Client, urls: dict[str, str], key: str, user: User, text: str) -> str:
    """Record `text` for `user`; returns the input id."""
    metadata = {
        "input_id": f"e2e-{user.label}-{uuid.uuid4()}",
        "user_id": user.user_id,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    response = http.post(
        urls["ingest"] + "/ingest",
        headers=user.headers(**{"x-api-key": key}),
        files={"metadata": (None, json.dumps(metadata)), "text": (None, text)},
        timeout=120,
    )
    if response.status_code != 200:
        raise SystemExit(f"ingest for {user.label} failed: HTTP {response.status_code}")
    return metadata["input_id"]


def first_chunk_key(input_id: str) -> str:
    """The vector key ingest gives a recording's first chunk (app/vector_store.py)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{input_id}:0"))


def topic_runs(stack: str, user: User, since_ms: int) -> list[tuple[float, float, str]]:
    """(start, end, status) of every queued topic run for `user` since `since_ms`, in seconds."""
    logs = boto3.client("logs", region_name=REGION)
    user_hash = user.index.removeprefix("user-")
    kwargs: dict[str, Any] = {
        "logGroupName": f"/aws/lambda/applepie-{stack}-story-labeling-api",
        "startTime": since_ms,
        "filterPattern": f'"topic_run_finished user_id_hash={user_hash}"',
    }
    runs = []
    while True:
        page = logs.filter_log_events(**kwargs)
        for event in page["events"]:
            fields = dict(part.split("=", 1) for part in event["message"].split() if "=" in part)
            end = event["timestamp"] / 1000
            runs.append((end - float(fields["seconds"]), end, fields["status"]))
        if "nextToken" not in page:
            return sorted(runs)
        kwargs["nextToken"] = page["nextToken"]


def run_topics(urls: dict[str, str], user: User) -> dict[str, Any]:
    with httpx.Client(auth=SigV4Auth(region=REGION), timeout=300) as signed:
        response = signed.post(
            urls["labeling"] + "/cluster-labels", headers={"x-ingest-user-id": user.user_id}
        )
    if response.status_code != 200:
        raise SystemExit(
            f"topic run for {user.label} failed: HTTP {response.status_code} {response.text[:200]}"
        )
    return response.json()


def get(http: httpx.Client, url: str, user: User | None) -> httpx.Response:
    return http.get(url, headers=user.headers() if user else {}, timeout=60)


def wait_for_podcast(http: httpx.Client, urls: dict[str, str], user: User, pid: str) -> str:
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        status = get(http, f"{urls['provision']}/podcasts/{pid}", user).json()["status"]
        if status in ("completed", "failed"):
            return status
        time.sleep(5)
    return "timeout"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stack", default="dev", choices=sorted(STACKS))
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--skip-podcasts", action="store_true")
    args = parser.parse_args()

    urls = STACKS[args.stack]
    vector_bucket = bucket(args.stack)
    s3v = boto3.client("s3vectors", region_name=REGION)
    check = Check()
    creds = load_users_file()
    ingest_key = secret(f"applepie-{args.stack}/ingest-api-key")
    provision_key = secret(f"applepie-{args.stack}/provision-api-key")

    with httpx.Client() as http:
        a = sign_in(http, creds["TEST_USER_1_EMAIL"], creds["TEST_USER_1_PASSWORD"], "A")
        b = sign_in(http, creds["TEST_USER_2_EMAIL"], creds["TEST_USER_2_PASSWORD"], "B")
        c = sign_in(http, creds["TEST_USER_3_EMAIL"], creds["TEST_USER_3_PASSWORD"], "C")
        print(f"INFO signed in A, B, C; indexes {a.index} {b.index} {c.index}")
        check(len({a.index, b.index, c.index}) == 3, "the three users have distinct indexes")

        if args.reset:
            for user in (a, b, c):
                if index_exists(s3v, vector_bucket, user.index):
                    s3v.delete_index(vectorBucketName=vector_bucket, indexName=user.index)
                    print(f"INFO reset: deleted test user {user.label}'s index")
            time.sleep(5)

        # Case 4: signed out.
        for path in ("/universe", "/podcasts"):
            status = get(http, urls["provision"] + path, None).status_code
            check(status == 401, f"case 4: signed-out {path} returns 401 (got {status})")

        # Case 0 / 5: before any recording.
        for user in (a, c) if args.reset else (c,):
            response = get(http, urls["provision"] + "/universe", user)
            check(
                response.status_code == 200 and response.json() == {"points": [], "edges": []},
                f"case 5: user {user.label} with no recordings gets an empty map "
                f"(HTTP {response.status_code})",
            )
            check(
                response.headers.get("cache-control") == NO_STORE,
                f"/universe for {user.label} is Cache-Control: {NO_STORE}",
            )
            check(
                not index_exists(s3v, vector_bucket, user.index),
                f"user {user.label} has no index before their first recording",
            )

        # Case 1: ingest, then run each user's topics.
        for user in (a, b):
            for number, topic in enumerate(TOPICS[user.label]):
                ingest(
                    http,
                    urls,
                    ingest_key,
                    user,
                    f"I remember {topic}. It was one of those days I keep coming back to, "
                    f"and when I think about {topic} I can still picture the light, the "
                    f"sounds and the people who were there with me. Memory {number}.",
                )
                if number == 0 and args.reset:
                    check(
                        index_exists(s3v, vector_bucket, user.index),
                        f"case 0: user {user.label}'s first recording created their index",
                    )
            print(f"INFO ingested {len(TOPICS[user.label])} recordings for {user.label}")
        # Let the post-ingest topic runs triggered by ingest settle before the
        # operator runs below, so none of them overwrites a later result.
        time.sleep(45)

        result_b = run_topics(urls, b)
        print(f"INFO topic run B: {result_b}")
        before_b = snapshot(s3v, vector_bucket, b.index)
        before_c = snapshot(s3v, vector_bucket, c.index)
        result_a = run_topics(urls, a)
        print(f"INFO topic run A: {result_a}")
        after_b = snapshot(s3v, vector_bucket, b.index)
        after_c = snapshot(s3v, vector_bucket, c.index)
        check(
            result_a["status"] == "completed" and result_b["status"] == "completed",
            "case 1: both users' topic runs completed",
        )
        check(
            digest(before_b) == digest(after_b) and len(after_b) > 0,
            f"running topics for A left B's index byte-for-byte unchanged "
            f"({len(after_b)} vectors, sha256 {digest(after_b)[:12]})",
        )
        check(before_c == after_c == {}, "running topics for A did not create or touch C's index")

        # Case 2: each map holds only the owner's points and topics.
        stored = {user.label: snapshot(s3v, vector_bucket, user.index) for user in (a, b)}
        for user, other in ((a, b), (b, a)):
            response = get(http, urls["provision"] + "/universe", user)
            body = response.json()
            ids = {point["id"] for point in body["points"]}
            labels = {point["label"] for point in body["points"]}
            own_keys = set(stored[user.label])
            # Centroid keys are derived from the cluster id alone (ADR-0003: a key is
            # namespaced by the index it lives in), so two users' first topics share a
            # key. Compare chunk keys across users, and check each centroid by its theme.
            other_keys = {
                key
                for key, vector in stored[other.label].items()
                if not vector["metadata"].get("is_centroid")
            }
            own_themes = {
                v["metadata"].get("clustering_theme") for v in stored[user.label].values()
            }
            owners = {v["metadata"].get("user_id") for v in stored[user.label].values()}
            check(response.status_code == 200 and len(ids) > 0, f"case 2: {user.label} sees a map")
            check(ids <= own_keys, f"case 2: every point in {user.label}'s map is in their index")
            check(
                not ids & other_keys,
                f"case 2: none of {other.label}'s points in {user.label}'s map",
            )
            check(owners == {user.user_id}, f"every vector in {user.label}'s index is theirs")
            check(
                labels <= own_themes,
                f"case 2: every topic label in {user.label}'s map is one of their own topics",
            )
            check(
                all(e["source_id"] in ids and e["target_id"] in ids for e in body["edges"]),
                f"case 2: every edge in {user.label}'s map joins their own points",
            )
            print(f"INFO {user.label}: {len(ids)} points, topics {sorted(labels)}")

        # Case 3: podcasts are owned.
        if not args.skip_podcasts:
            podcast_ids: dict[str, str] = {}
            for user in (a, b):
                label = next(
                    p["label"]
                    for p in get(http, urls["provision"] + "/universe", user).json()["points"]
                )
                response = http.post(
                    urls["provision"] + "/podcasts",
                    headers=user.headers(**{"x-api-key": provision_key}),
                    json={"label": label},
                    timeout=60,
                )
                check(response.status_code == 202, f"case 3: {user.label} creates a podcast")
                podcast_ids[user.label] = response.json()["id"]
            for user in (a, b):
                status = wait_for_podcast(http, urls, user, podcast_ids[user.label])
                check(status == "completed", f"case 3: {user.label}'s podcast {status}")
            for user, other in ((a, b), (b, a)):
                listed = get(http, urls["provision"] + "/podcasts", user)
                listed_ids = {item["id"] for item in listed.json()}
                check(
                    podcast_ids[user.label] in listed_ids
                    and podcast_ids[other.label] not in listed_ids,
                    f"case 3: {user.label}'s /podcasts lists theirs and not {other.label}'s",
                )
                check(listed.headers.get("cache-control") == NO_STORE, "/podcasts is no-store")
                theirs = get(http, f"{urls['provision']}/podcasts/{podcast_ids[other.label]}", user)
                check(
                    theirs.status_code == 404,
                    f"case 3: {user.label} gets 404 for {other.label}'s podcast "
                    f"(got {theirs.status_code})",
                )
            listed_c = get(http, urls["provision"] + "/podcasts", c).json()
            check(listed_c == [], "case 5: user C has no podcasts")

        # Case 6: two recordings by A within 10 seconds, no operator run.
        since_ms = int(time.time() * 1000)
        started = time.monotonic()
        quick = [
            ingest(http, urls, ingest_key, a, f"I remember {topic}. Quick recording {n}.")
            for n, topic in enumerate(
                [
                    "the copper kettle whistling in my aunt's narrow kitchen",
                    "slicing quinces for jam with my aunt beside the copper kettle",
                ]
            )
        ]
        elapsed = time.monotonic() - started
        check(elapsed < 10, f"case 6: two recordings by A within 10 s ({elapsed:.1f} s)")
        wanted = {first_chunk_key(input_id) for input_id in quick}
        deadline = time.monotonic() + 600
        labeled: set[str] = set()
        while time.monotonic() < deadline and labeled != wanted:
            time.sleep(15)
            stored_a = snapshot(s3v, vector_bucket, a.index)
            labeled = {
                key
                for key in wanted
                if key in stored_a and "clustering_theme" in stored_a[key]["metadata"]
            }
        on_map = {
            point["id"] for point in get(http, urls["provision"] + "/universe", a).json()["points"]
        }
        check(
            labeled == wanted and wanted <= on_map,
            f"case 6: both quick recordings carry a topic and are on A's map "
            f"({len(labeled)}/2 labeled, {len(wanted & on_map)}/2 on the map)",
        )
        time.sleep(20)  # the last run's log line
        runs = topic_runs(args.stack, a, since_ms)
        overlaps = [
            (earlier, later)
            for earlier, later in zip(runs, runs[1:], strict=False)
            if later[0] < earlier[1]
        ]
        check(
            len(runs) >= 1 and not overlaps,
            f"case 6: A's {len(runs)} queued topic runs never overlapped "
            f"({[(round(e - s_, 1), status) for s_, e, status in runs]})",
        )

    print(
        "RESULT " + ("all checks passed" if not check.failures else f"{len(check.failures)} failed")
    )
    return 0 if not check.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
