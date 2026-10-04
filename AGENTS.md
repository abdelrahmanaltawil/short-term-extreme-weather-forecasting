# Instructions for AI coding assistants

This project follows `doc/software_guidelines.md`. Read it before changing code and
apply its review checklist (§11) to your own changes.

In this repository:

- Organise code by its reason to change; keep what changes together in one place.
  Do not split a function just to make it shorter.
- Keep the pipeline explicit in the entry point. Do not add protocols with one
  implementation, containers, dependency-injection frameworks, strategy classes or
  modules of forwarding wrappers.
- Settings that travel together are one frozen dataclass built at the top. Do not
  add a setting that cannot change the result, and do not add placeholders.
- No flag arguments: a boolean or mode string that selects between two behaviours
  is two functions.
- Inside the program, data has a shape: dataclasses instead of dicts, enums instead
  of magic strings, value objects that validate themselves once. Dicts and raw
  payloads stay at the boundary and are converted to domain objects there.
- Raise errors at the source instead of returning `None` for callers to check.
- Name things for what they do, replace magic numbers with module constants, and
  write comments that say why. Never leave commented-out code.
- Before deleting a branch or a fallback, search the whole repository (source,
  scripts, tests, notebooks) for callers and say what you found.
- Run `ruff format` and `ruff check` on the whole tree and the full test suite before
  finishing. For a refactor, compare outputs against the previous code and list the
  intended differences explicitly.
- Do not commit. Report what changed, what was verified and what was not.
