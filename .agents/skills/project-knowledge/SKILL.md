---
name: project-knowledge
description: |
  How this project is built: architecture, conventions, configuration, skills and pipelines,
  deployment, and operations. Use whenever the project itself is changed, extended, debugged,
  deployed, or explained, including small fixes and questions about how something in it works.
---

# Project Knowledge

Authoritative project documentation for **VoiceToText Bot** (`Voice-To-Text`). `CONCEPT.md` in the
repository root is a historical initial draft and does not own current facts.

## Core References

All durable project facts live in `references/`:

- **[project.md](references/project.md)** — Purpose, audience, problem, live capabilities, priorities, and scope boundaries
- **[architecture.md](references/architecture.md)** — Tech stack, module structure, external integrations, data flow, SQLite data model, limits, and sensitive-data boundaries
- **[patterns.md](references/patterns.md)** — Project-specific code patterns, Telegram UX conventions, business rules, Git workflow, and testing/CI gates
- **[deployment.md](references/deployment.md)** — Home-machine Docker Compose setup, `.env` configuration names, SDD delivery and rollback, monitoring, and backup status

## How to Use

Load only the references needed for the current task:

- Starting a feature or checking scope/priorities — [project.md](references/project.md), [architecture.md](references/architecture.md), [patterns.md](references/patterns.md)
- Changing handlers, services, or SQLite schema — [architecture.md](references/architecture.md), [patterns.md](references/patterns.md)
- Working on Telegram output, commands, or access/LLM rules — [patterns.md](references/patterns.md)
- Deploying, configuring `.env`, checking logs, or setting up backups/CI — [deployment.md](references/deployment.md), [patterns.md](references/patterns.md)
