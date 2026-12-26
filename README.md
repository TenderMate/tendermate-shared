# tendermate-shared

Shared code for TenderMate services, consumed by `tendermate-backend`, `tendermate-searching-agent`,
`tendermate-import-agent` and `tendermate-apply-agent` as a git dependency pinned to a release tag.

- `proto/search_service.proto`: the gRPC `SearchService` contract (backend → searching-agent),
  package `tendermate.agent.v1`.
- `proto/apply_service.proto`: the gRPC `ApplyService` contract (backend → apply-agent), package
  `tendermate.apply.v1`: `FillApplication` (the bid snapshot `ApplicationPayload` in — `schema_version`
  2: the legal entity's requisites are `repeated Requisite`, one without `is_public` is a secret,
  and proto3 does not send `false`, so an unset one reads as a secret —, a stream of
  `ApplyEvent` out: `stage`, `field`, `shot`, `human`, `notes`, `journal` (one action journal
  record, keys and codes only, sent in order before `done`), `done`), `CancelApply`,
  `SignalApply` (`LOGIN_DONE`), `PrepareBid` (tender-apply T9). Enum values lose their prefix in
  the stubs (`Signal.UNSPECIFIED`, `Signal.LOGIN_DONE`).
- `tendermate_shared.grpc`: betterproto stubs generated from the protos and committed to git.
- `tendermate_shared.agents`: `BaseAgent` scaffolding, `AgentInput` / `AgentResult`;
  `agents.telemetry.LlmTelemetryCallback`: the `llm.*` metrics of every chat-model call (count,
  duration, `llm.tokens.prompt` / `cached` / `completion` / `reasoning`, `llm.truncated`, and
  `llm.cost`, the DeepSeek list price in USD from `agents/usage.py`: update it when the prices or
  the model names change; a model without a price logs a warning at startup).
  Strict replies: use `StrictPydanticOutputParser`, never LangChain's `PydanticOutputParser`, which
  repairs cut JSON (`{"items": [` becomes an empty list). A reply cut by the output token limit
  (`finish_reason="length"`) raises `TruncatedReplyError` and is never retried. The reply itself
  goes neither to the logs nor to Sentry, only to the LLM trace.
  Token budget: `with llm_budget(LlmBudget("search_job", n)):` counts every model call of the block
  (parallel tasks and context-copying threads included; budgets nest) and `LlmBudgetCallback` on
  the model raises `LlmBudgetExceeded` before the next call once it is spent. Without a limit
  (`LlmBudget("search_product")`) it only measures. Each block ends with the metric
  `llm.budget.spent{scope, exceeded}` (tokens of one product, document or job; `exceeded` = a call
  was refused). Code that calls a model without `BaseAgent` asks `check_llm_budgets()` first.
  Untrusted text: `Fences("tender", "product_page")` names every tag of a prompt; `wrap(text, tag)`
  escapes look-alike tags in the text, `note` is the sentence for the system prompt.
  Opt-in parse retry: an agent with `parse_attempts > 1` whose `_parse_response` raises
  `OutputParserException` (empty or unparsable reply) is called again, and after the last attempt
  `_on_parse_failure` raises (default) or returns a fallback via `_degrade` (one Sentry event);
  metrics `llm.parse_retry{agent, reason}` / `llm.parse_failed{agent}`. `AgentProfile.json_output`
  asks the provider builder for JSON mode.
- `tendermate_shared.build_info`: `load_build_info(service, path)`, the release identity read
  from `build_info.json` (version, git SHA, Sentry release).
- `tendermate_shared.observability`:
  - `report_handled_issue`, `job_id_var`, `JobIdFilter`;
  - `metrics`: `count` / `distribution` / `gauge` sent to Sentry and Prometheus at once;
  - `telemetry`: the tm-obs half of each service's `init_telemetry` (OTLP export of metrics and
    logs, process runtime metrics, event-loop lag, Pyroscope profiles, the Phoenix span filter).
    In traces, prompts, replies and error texts of LLM spans go to Phoenix only:
    `obs_span_processor` strips them (an allow list of attributes) before Tempo; the trace id is
    the same in both. Logs are not filtered: never log a tender text or a reply;
  - `rpc`: OpenTelemetry for the grpclib `SearchService`, client (backend) and server (agent)
    halves.

  `metrics` and `rpc` need only `opentelemetry-api` (a core dependency, a no-op without an
  SDK). `telemetry` and Sentry capture need the `observability` extra: services depend on
  `tendermate-shared[observability]`.
- `tendermate_shared.auth`: service-to-service auth with Keycloak access tokens (OAuth2 Client
  Credentials). Each service is a confidential client of the realm; what it may call is a client
  role of the callee.
  - caller: `ServiceTokenProvider` (this service's token, cached until a minute before expiry;
    concurrent callers share one request; `scope=` requests an optional client scope: a caller
    of several services takes one provider per callee, so each token carries only that callee's
    audience and role), `ClientCredentialsAuth` (`httpx.Auth`: Bearer header,
    a 401 renews the token and resends once), `GRPC_AUTH_METADATA_KEY` (`authorization`, value
    `Bearer <token>`) for grpclib;
  - callee: `ServiceTokenVerifier.verify(token, role=…)` (RS256 by the realm JWKS, `iss`, `aud`
    = own client id, `typ=Bearer`, the role in `resource_access[<own client id>]`) → the
    `ServiceCaller` (`azp`, `sub`); `access_token_claims(token)` = the same checks without the
    role, for a service that also takes users' tokens (the backend adds its `azp` check);
    `bearer_token(header)`; an unknown `kid` refetches the JWKS at most once per 30 s, failed
    attempts included (forged tokens cannot turn every request into a call to Keycloak);
  - errors: `TokenRequestFailed` (Keycloak refused the credentials), `AuthServerUnavailable`
    (Keycloak down), `InvalidServiceToken` (→ 401), `MissingServiceRole` (→ 403), all
    `ServiceAuthError`; metrics `service_auth.token{result}` and `service_auth.verify{result}`.

## Development

```bash
make install-dev   # uv sync --group dev
make proto         # regenerate src/grpc after editing proto/*.proto
make lint
uv run ruff format --check .
uv run pytest
```

CI (`tests.yml`) runs the same three on every PR.

After editing a proto, run `make proto` and commit `src/grpc/`: the `Proto stubs freshness`
check fails the PR if the committed stubs are out of date. A new proto package also needs its
`tendermate_shared.grpc.…` subpackages listed in `pyproject.toml` (`[tool.setuptools] packages`).

## Releases

Every push to `main` is a release (`.github/workflows/release.yml`): the version in
`pyproject.toml` is bumped, tagged `vX.Y.Z` and published as a GitHub Release with the wheel and
sdist. The workflow also records the released branch as merged into `main`, so that after a squash
merge the next `develop` → `main` PR shows only new changes. The bump level comes from the commit
messages since the last tag:

| Commit message                          | Bump  | Example         |
|-----------------------------------------|-------|-----------------|
| `<type>!: …` or `BREAKING CHANGE` in body | major | 0.4.0 → 1.0.0 |
| `feat: …` / `feat(scope): …`            | minor | 0.4.0 → 0.5.0   |
| anything else                           | patch | 0.4.0 → 0.4.1   |

To release a specific version, set it in the PR with `uv version X.Y.Z`: a version that differs
from the last tag is released as-is.

## Using a new version in a service

Services pin a tag and never pick up a new release on their own. After a release (check the
[Releases](https://github.com/TenderMate/tendermate-shared/releases) page for the number), open a
PR in each service that needs it:

```bash
git switch -c chore/shared-v0.5.0 origin/develop
uv add --raw "tendermate-shared @ git+https://github.com/TenderMate/tendermate-shared.git@v0.5.0"
uv run pytest
git commit -am "build: bump tendermate-shared to v0.5.0"
```

This changes only the dependency line in `pyproject.toml` and the pinned commit in `uv.lock`;
Dockerfiles, CI and Amvera need no changes (images install exactly what `uv.lock` pins). Merging
the PR through `develop` → `main` releases and deploys the service. Its `/health` then reports
`"shared_version": "0.5.0"`.

- Use `uv add --raw`. Plain `uv add` moves the URL into `[tool.uv.sources]` and leaves a bare
  `tendermate-shared` in the dependencies, which a non-uv install would look up on PyPI.
  `uv lock --upgrade-package tendermate-shared` does not move the tag.
- Not every service has to move at once: bump the ones that need the change, but don't let them
  drift apart for long (`/health` shows who runs what).
- Changing the gRPC contract: adding fields is compatible in any deploy order. Removing or
  incompatibly changing a field is a major release; deploy the server (searching-agent) before
  the client (backend).
