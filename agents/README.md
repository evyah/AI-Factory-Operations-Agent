# Open agents

Open source, air-gap-ready replacements for the AI Factory Operations Agent components that are
distributed only as private registry images. Each one serves the same contract as the component it
replaces, so the existing OpenClaw plugins, skills and UI work unchanged.

| Agent | Replaces | Status |
| --- | --- | --- |
| [common](common/) | (shared library) | ready |
| research | research agent (`iraop`) | in progress |
| hardware | Hardware Agent (`diagnostic-agent`) | in progress |

Read [the shared conventions](../docs/open-agents/CONVENTIONS.md) before adding or changing an agent.
