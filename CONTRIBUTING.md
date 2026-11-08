# Contributing

Use the branch assigned in the root README. Keep changes within your service directory unless a shared change is necessary. Open a pull request into `main` with the behavior changed, exact setup commands, tests, and known limitations. Rebase or merge the current `main` before review. Do not force-push a shared branch.

Keep names and comments plain and specific. Use a small, purposeful folder structure. Do not add decorative icons, generated filler documentation, assistant attribution, agent configuration, or editor workspace files. Keep original project documents in `docs/`; do not duplicate them elsewhere.

Commit source, compatible dependency locks, schemas, small controlled fixtures, and sanitized reports. Never commit raw emails, uploaded files, datasets, binary models, notebooks with outputs, virtual environments, caches, secrets, or private scan reports. Check `git status` and the staged diff before every commit. Keep credentials in runtime environment variables or an approved secret store.

Contract version 1.0 follows the implementation guide. Preserve strict fields, IDs, limits, result semantics, and error envelopes. Discuss breaking changes with all owners before implementation; update the version, schemas, examples, and compatibility tests together. Contract examples contain reserved demonstration domains and illustrative scores.

Before a service handoff, reproduce setup from the lockfile, run its tests, start it on its assigned port, and demonstrate both successful and failure inputs without another service running. Include the source commit, dataset and split hashes, model manifest and checksum, metrics, latency hardware, and tracking run ID where applicable. Document missing coverage instead of returning a clean result.

Integration follows the guide: gateway mocks, message, URL, scanner, explanations, full end-to-end checks, then shared deployment review. Do not deploy an individually tested service as the finished project.
