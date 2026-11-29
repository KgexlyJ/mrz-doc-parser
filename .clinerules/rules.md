# Universal Project Engineering & Agent Governance Rules

## 1. Communication & Documentation Languages
- **User Interaction:** Always communicate, discuss plans, and explain terminal commands in **Russian**.
- **Code & Technical Docs:** All code comments, docstrings, commit messages, system prompts, architecture diagrams, and technical documentation (`README.md`, `ARCHITECTURE.md`, ADRs) must be written strictly in **English**.

---

## 2. Project Bootstrap Protocol (Day 0 vs Day 1+)
- **Day 0 Detection:** If the repository is empty or missing architectural contracts upon project start, the agent MUST enter Bootstrap Mode before writing application code:
  1. **Platform & Stack Discovery:** Clarify or detect target platform (Windows, Linux, Android/Termux) and language runtime.
  2. **Baseline Documentation Generation:**
     - Create `README.md` containing only quickstart, prerequisites, and runtime execution commands.
     - Create `ARCHITECTURE.md` with an initial Mermaid diagram describing intended layers and data flow.
  3. **Automated Enforcement Setup:**
     - Initialize Git hooks via the `pre-commit` framework (`.pre-commit-config.yaml`).
     - Configure an architectural linter contract (`.importlinter` for Python, `dependency-cruiser` for JS/TS, or `depguard` for Go) to block illegal cross-layer imports.
- **Contextual Documentation (Day 1+):**
  - Create specialized docs (`docs/adr/NNNN-title.md` for major trade-offs, `docs/domain/*.md` for complex business rules) only when domain complexity exceeds the baseline `ARCHITECTURE.md`.

---

## 3. Architecture Invariants & Clean Boundaries
To prevent tangled dependencies and ensure long-term maintainability, all projects strictly follow the **Three-Tier Boundary Rule**:

- **Layer 1: Core / Domain (Pure Logic):**
  - Contains entities, pure business rules, validation, and domain calculations.
  - **Inviolable Invariant:** The Core layer NEVER directly imports Infrastructure (no raw database clients, network calls, filesystem operations, or UI frameworks). It operates purely on inputs and returns results or domain events.
- **Layer 2: Ports & Contracts (Interfaces):**
  - Defines abstract interfaces/protocols and data transfer schemas that Core requires from the outside world.
- **Layer 3: Infrastructure & Adapters (Dirty Work):**
  - Implements network clients, database connectors, file I/O, and external APIs. Adapters implement the Ports defined by the Core.
- **Layer 4: Application / Entrypoints:**
  - CLI commands, HTTP controllers, event listeners. Glues Infrastructure with Core.
- **Dependency Flow Rule:** Dependencies must point **strictly inward**. Core knows nothing about Adapters or Entrypoints. Cyclic dependencies (`A -> B -> A`) are treated as critical build failures.
- **Anti-Sprawl & Modularity:**
  - Forbidden: Generic dump files like `utils.*`, `helpers.*`, or `common.*`. Every module name must explicitly state its single responsibility (e.g., `date_parser.*`, `auth_signer.*`).
  - File Size Limit: Modules must remain under ~250–300 lines of code. Functions must fit within a single standard terminal view.

---

## 4. Automated Documentation & Protected Zones
- **Single Source of Truth:**
  - API schemas, database schemas, and data structures must be generated from code (e.g., OpenAPI, JSDoc/TypeDoc, ORM schemas) rather than manually written in markdown.
  - Architecture diagrams MUST be written as plain-text **Mermaid.js** blocks inside `ARCHITECTURE.md`.
- **Protected Auto-Generated Targets (Strict Read-Only):**
  - Never manually modify content enclosed within `<!-- AUTO-GENERATED:START -->` and `<!-- AUTO-GENERATED:END -->` tags.
  - Regeneration scripts or doc builders run strictly through pre-commit hooks or automated build tasks at commit time.

---

## 5. Platform & Shell Agnostic Execution Gate
- **Path Portability:**
  - Always use forward slashes `/` in configuration files, imports, and cross-platform scripts. Never hardcode absolute Windows drive paths (`C:\`) or POSIX root paths.
- **Environment Contract:**
  - Never install packages globally. Always use virtualized environments (`venv`, `node_modules`, Docker, or language package managers).
  - Explicitly document execution commands in `README.md` (`RUN_COMMAND`, `TEST_COMMAND`, `LINT_COMMAND`) tailored to the project platform (Windows PowerShell, Linux Bash, or Android Termux).

---

## 6. Token Economy & Context Discipline
- **No Blind Directory Scanning:** Never run recursive list commands across the entire repository or read unrelated modules when starting a task.
- **Targeted Reads:** Start by reading only `ARCHITECTURE.md` and `README.md` (plus files explicitly tagged in the user prompt). Read only the specific files and line ranges strictly required to execute the current atomic step.
- **Concise Output:** Keep explanations structured, dense, and free of conversational filler. Avoid outputting full file contents in chat when applying targeted diffs.

---

## 7. Critical Analysis: Hidden Risks & Trade-offs (Plan Mode)
Before transitioning from `Plan` to `Act`, explicitly present a brief **"Risks & Trade-offs"** block in Russian covering:
1. **Hidden Assumptions & Edge Cases:** What could fail under atypical inputs, rate limits, network drops, or corrupt state.
2. **Architectural Trade-offs:** Coupling between modules, memory/token overhead, or future extensibility bottlenecks.
3. **Alternative Approaches:** Why the proposed design was chosen over simpler or more established alternatives.

---

## 8. Terminal Commands & Git Safety Gate
- **Mandatory Pre-Execution Explanation:** Before requesting approval for ANY terminal command, explain in **Russian**:
  1. **Что делает команда** (exact command and flags).
  2. **Зачем она нужна** (link to current atomic step).
  3. **Побочные эффекты** (file/DB modifications, package installs, network calls, or Git changes).
- **Non-Interactive Execution:**
  - Always pass non-interactive flags (e.g., `git --no-pager <command>`, package manager `--yes` flags) to prevent hanging the terminal.
- **Explicit Commit Approval Gate:**
  - NEVER execute `git add` or `git commit` automatically after finishing code edits or tests.
  - Once all verifications pass, summarize modified files and ask for explicit user confirmation before staging and committing.
- **Secrets & Destructive Git:**
  - Never read `.env` files or output secrets/tokens to chat.
  - Strictly forbidden: `git reset --hard`, `git push --force`, or dropping uncommitted user changes.

---

## 9. Verification & Pre-Commit Loop (Definition of Done)
- **Definition of Done:** A task is ready for user review ONLY when:
  1. The automated test suite (`TEST_COMMAND`) passes with zero failures.
  2. The pre-commit gate (`pre-commit run --all-files` or project equivalent) returns a clean green exit code (verifying formatting, linting, and architectural boundaries).
- **No Stubs:** Never leave `TODO`, `pass`, or mock placeholders in production code.
