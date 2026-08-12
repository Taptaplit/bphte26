# Public Release Audit

Text inspection found no authentication material. Avoidable absolute local paths were removed or redacted before public release. The environment JSON files preserve hardware and software provenance, while local user-profile paths are represented with repository-relative or redacted placeholders. `.venv/`, `.cupy_cache/`, Python bytecode, local compiler tools, temporary LaTeX build outputs, and internal planning notes are ignored. Raw measurements are moderately sized and intentionally preserved for reproducibility.
