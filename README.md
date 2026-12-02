# tendermate-shared

Shared code for TenderMate services, consumed by `tendermate-backend`, `tendermate-searching-agent`
and `tendermate-import-agent` as a git dependency pinned to a release tag.

- `proto/search_service.proto`: the gRPC `SearchService` contract (backend → searching-agent).
- `tendermate_shared.grpc`: betterproto stubs generated from the proto and committed to git.
- `tendermate_shared.agents`: `BaseAgent` scaffolding, `AgentInput` / `AgentResult`;
  `agents.telemetry.LlmTelemetryCallback` (the `llm.*` metrics of every chat-model call).
- `tendermate_shared.build_info`: `load_build_info(service, path)`, the release identity read
  from `build_info.json` (version, git SHA, Sentry release).
- `tendermate_shared.observability`:
  - `report_handled_issue`, `job_id_var`, `JobIdFilter`;
  - `metrics`: `count` / `distribution` / `gauge` sent to Sentry and Prometheus at once;
  - `telemetry`: the tm-obs half of each service's `init_telemetry` (OTLP export of metrics and
    logs, process runtime metrics, event-loop lag, Pyroscope profiles, the Phoenix span filter);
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

## Contract (`proto/search_service.proto`)

`SearchService`, backend = client, searching-agent = server:

- `SearchProducts(SearchRequest) → stream SearchEvent`: a `ProductStarted` when a product enters
  the pipeline, then one `MatchResult` per (product, site) pair.
- `CancelJob(CancelJobRequest) → CancelJobResponse`.
- `OnboardSite(OnboardSiteRequest) → stream OnboardSiteEvent`: onboards or re-checks one supplier
  site. Any number of `OnboardStep` (`probe` / `discover` / `verify` / `register`), then exactly
  one `OnboardResult`: `status` `ok` / `blocked` / `login_required` / `browser_only` / `failed`,
  `adapter_json` and `kind` only with `ok`, `report` is Russian text for the UI. Same caller role
  as `SearchProducts`.

Sites: `SearchRequest.sites` carries `Site {site_id, domain, name, adapter_json}` on every
request (the agent stores nothing). `adapter_json` is opaque here: the searching agent owns its
schema, the backend stores it.

- `SearchRequest.sites` is never empty: the backend sends its built-in default site as a `Site`
  too;
- empty `Product.site_ids` = every site of the request;
- `MatchResult.site_id` is always set: the request's site this result is for;
- `MatchResult.site_error` = `blocked` / `adapter_broken` (with `error = true`): the site failed,
  not the search for this product.

Sale terms (`price_unit`, `order_multiple`, `unit_conversions`) mean the same on `MatchResult`
(for its `url`) and on `AnalysisRecord` (for a candidate). `UnitConversion.source` is `site` /
`specs` / `name`.

## Development

```bash
make install-dev   # uv sync --group dev
make proto         # regenerate src/grpc after editing proto/search_service.proto
make lint
uv run pytest
```

After editing the proto, run `make proto` and commit `src/grpc/`: the `Proto stubs freshness`
check fails the PR if the committed stubs are out of date.

## Releases

Every push to `main` is a release (`.github/workflows/release.yml`): the version in
`pyproject.toml` is bumped, tagged `vX.Y.Z` and published as a GitHub Release with the wheel and
sdist. The bump level comes from the commit messages since the last tag:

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
- v0.6.0 (multi-site search) does not support v0.5.x services: the backend and the
  searching-agent move to it and are deployed together. It renamed `MatchResult.etm_url` …
  `etm_unit_conversions` to `url` … `unit_conversions` (numbers kept); a service updates its code
  in the same PR that moves its pin.
