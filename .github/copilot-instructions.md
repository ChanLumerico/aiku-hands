This repository's instructions for AI coding agents are in [AGENTS.md](../AGENTS.md) at the repository root.
Read it before making changes: it gives the exact baseline (lerobot 0.7.0 ACT, E003 config), what an
improvement proposal may and must not change (the evaluation protocol in ADR-0004 is fixed), where new code
goes (`src/aiku_hands/`), hardware limits (fp32; MPS, CUDA sm_86 and sm_61), and the smoke-test and PR rules.
`CLAUDE.md` and machine-specific docs describe the maintainer's machines and do not apply to contributors.
