# Guidance for AI coding agents

This file is for AI coding agents (e.g. Claude Code, GitHub Copilot, Cursor,
Codex, aider, ...) working in this repository. If you are such an agent,
please follow the guidance below.

## Where to find things

- Code style tidiness is managed through `pre-commit`
  (see [`.pre-commit-config.yaml`](.pre-commit-config.yaml)):
  e.g. `black`-compatible formatting, import sorting, whitespace cleanups, ...
  Make sure `pre-commit` is in the loop (e.g. by running `pre-commit run`)
  when constructing commits or pull requests.
- The unit test suite is `pytest` based and lives under `tests/`.
  Add or update tests accordingly for newly added features, subcomponents or behavior changes.
- User-facing and other non-trivial changes should get an entry in `CHANGELOG.md` under the
  first section (usually marked with `In progress`),
  per the existing [Keep a Changelog](https://keepachangelog.com)
  format used in that file.
  - Append new entries at the *bottom* of the section, not the top.
  - Keep entries concise. Avoid going into technical detail.
    Instead, prefer linking to related GitHub issue(s).

## Relation with other projects

The openeo-python-driver project has a direct relationship with some other openEO projects,
which should be taken into account when designing and implementing changes:

- [openeo-python-client](https://github.com/Open-EO/openeo-python-client),
  the official Python client for the openEO API.
  First, this client library is used by end users to interact with openEO backends,
  often powered by openeo-python-driver in some way.
  Second, various utilities from the client library are directly
  (re)used in openeo-python-driver.
- [openeo-geopyspark-driver](https://github.com/Open-EO/openeo-geopyspark-driver),
  the GeoPySpark/GeoTrellis based openEO backend implementation.
  The separation is not perfect, but generally speaking:
  openeo-python-driver takes care of handling the REST API side of the backend
  and general openEO process graph processing,
  while openeo-geopyspark-driver focuses on the raster data processing side of the backend.
- [openeo-aggregator](https://github.com/Open-EO/openeo-aggregator),
  an openEO compatible backend that federates multiple openEO backends
  and exposes these through a single API endpoint.

Changes in openeo-python-driver can affect these projects,
so prefer backward-compatible interface changes and flag any needed follow-ups.
Also, make sure to handle versioning appropriately.
E.g. bump the openeo-python-driver version when downstream projects
might need to explicitly depend on a new feature,
or raise the minimum `openeo` (client) dependency version
when relying on new openeo-python-client features.

## Scope of changes

- Keep feature branches and pull requests focused on a single, well-scoped change.
  Avoid drive-by refactors or unrelated fixes bundled into the same pull request.
- Don't introduce new dependencies or broad API changes without clear
  justification.

## Motivation

Reviewing a pull request takes maintainer time regardless of who or what wrote it, so
every pull request should be traceable to a genuine need:

- Link the existing GitHub issue(s) it addresses, or, if there isn't one,
  describe the concrete real-world openEO/earth-observation use case or
  bug that motivates the change.
- Don't open pull requests to solve problems invented by scanning the
  codebase for generic "possible improvements" (style nits, speculative
  abstractions, unrequested refactors) without a concrete underlying need.
  This applies whether the pull request is initiated by a human prompting an agent
  or by an agent operating autonomously.
  "My AI agent found something to fix" is not, by itself, sufficient motivation.

## Disclosure

This project welcomes AI-assisted contributions, but as maintainers we
want to be able to weigh a pull request appropriately, so please help us do that:

- If you are an AI agent authoring or substantially contributing to a
  commit or pull request, say so in the pull request description
  (e.g. "This PR was drafted with the help of $TOOL_OR_AGENT_NAME").
  A short note is enough, no need for elaborate disclaimers.
- Human contributors using AI assistance (autocomplete, chat-based
  coding agents, etc.) are likewise encouraged to mention it in the pull request
  description when the assistance was substantial.
- Regardless of how a change was produced, the person opening the pull request is
  expected to understand the change, be able to explain the reasoning
  behind it, and respond to review feedback on it.
