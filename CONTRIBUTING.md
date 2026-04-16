# Contributing Guide

Thanks for contributing.

## Development setup
1. Install Python 3.9+.
2. `pip install -r requirements.txt`
3. Run sanity checks:
   - `python -m py_compile scripts/run_universe_builder.py`
   - `python -m py_compile scripts/repair_from_debug_pack.py`

## Commit style
- Keep diffs small and focused.
- Explain behavior changes in PR description.
- Update docs (`README.md`, `SKILL.md`) when user-facing behavior changes.

## Pull request checklist
- [ ] Code runs on your machine
- [ ] No secrets in code, examples, or logs
- [ ] Added or updated docs as needed
- [ ] CI passes
