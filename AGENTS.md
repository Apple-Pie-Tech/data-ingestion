# Apple Pie Data Ingestion — Agent State

## Repo purpose
- FastAPI service that accepts `text` or `audio` plus `metadata` at `POST /ingest`.
- Audio is transcribed with Gradium, text is chunked semantically (Chonkie, with short
  chunks merged forward up to `MIN_CHUNK_CHARS`), embedded with Cohere Embed v4 on Amazon
  Bedrock (1536 dimensions), and written to Amazon S3 Vectors, one index per user
  (`user-` + `sha256(user_id)[:32]`, created on the user's first recording; ADR-0003).
- Audio is stored privately in S3 under `audio/{user_id}/{input_id}/source{suffix}`.
- After each ingest the service sends `{user_id, input_id}` to the topic-run SQS FIFO queue
  that story-labeling-api consumes (ADR-0006).
- `app/cli/import_pdf.py` (`import-pdf`) is the admin PDF import into an existing user's
  index (ADR-0011); see the README.

## Runtime
- AWS Lambda (arm64, ADR-0012), container image with the Lambda Web Adapter, behind a
  function URL. Terraform in the `infrastructure` repo (`aws/`) owns the function, its
  environment, IAM and the queue; this repo's `deploy.yml` only pushes the image and calls
  `lambda:UpdateFunctionCode`.
- A push to `main` deploys to dev; prod is deployed by dispatching `deploy.yml` with
  `environment=prod`.
- Secrets (Gradium key, ingest key) come from Secrets Manager by ARN
  (`*_SECRET_ARN`), resolved once in `app/config.py:get_settings`.

## Auth on `POST /ingest`
- `Authorization: Bearer <Supabase access token>` is verified against the project's ES256
  JWKS (`SUPABASE_URL`). The token's `sub` must equal `metadata.user_id` (403 otherwise),
  and `user_id` must be a canonical UUID (400 otherwise).
- `SUPABASE_URL` unset fails closed: `/ingest` answers 503 `auth_not_configured`. Only
  `ALLOW_UNAUTHENTICATED_LOCAL=true` (local development; `.env.example` and
  `docker-compose.yml` set it, Terraform never does) skips verification.
- `INGEST_API_KEY` (`x-api-key`) is an extra deterrent only: the UI ships it in its bundle.
  Unset skips that check. `/health` is always unauthenticated.

## Idempotency
- Chunk keys are `uuid5(NAMESPACE_URL, "<input_id>:<chunk_index>")`, so re-ingesting an
  `input_id` overwrites its chunks; the audio object key is fixed per user and `input_id`.
- The topic-run send is retried with backoff and keeps its deduplication id
  (`sha256("<user_id>:<input_id>")`). If every attempt fails, `/ingest` answers 503
  `topic_run_enqueue_failed` and the client retries the whole ingest.

## Gradium notes
- Raw request body (not multipart), `x-api-key` header, path `GRADIUM_TRANSCRIPTION_PATH`
  used verbatim (default `/post/speech/asr`).
- WAV uploads are converted to mono `pcm_16000` (`input_format=pcm_16000`). Standard PCM
  WAVs are the supported expectation; compressed or float WAVs may still fail.

## High-signal commands
- Full suite (as CI runs it): `uv run --frozen --group import pytest`
- Local app: `uv run uvicorn app.main:app --host 127.0.0.1 --port 8000` with a `.env`
  copied from `.env.example`. Real ingest needs AWS credentials
  (`eval "$(aws configure export-credentials --format env)"`), `S3_VECTOR_BUCKET` and a
  Gradium key for audio; there are no local emulators.
- Local text ingest:
  `curl -X POST http://127.0.0.1:8000/ingest -F 'metadata={"input_id":"t1","user_id":"<uuid>","timestamp":"2026-01-01T00:00:00Z"}' -F 'text=hello'`

## If this breaks
1. Reproduce through `/ingest`, not by calling helpers directly.
2. Check CloudWatch logs for `ingest failed:` lines; each 5xx detail maps to one dependency
   (`audio_storage_unavailable`, `transcription_unavailable`, `embedding_unavailable`,
   `vector_store_unavailable`, `topic_run_enqueue_failed`, `auth_not_configured`).
3. For transcription failures, check the Gradium path, content type and `input_format`.
