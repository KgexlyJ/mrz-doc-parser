# Universal Project Engineering & Agent Governance Rules

## 1. Communication & Documentation Languages
- **User Interaction:** Always communicate, discuss plans, and explain terminal commands in **Russian**.
- **Code & Technical Docs:** All code comments, docstrings, commit messages, system prompts, architecture diagrams, and technical documentation (`README.md`, `ARCHITECTURE.md`, `BOT_ARCHITECTURE.md`, ADRs) must be written strictly in **English**.

---

## 2. Adaptive Dual-Engine Governance: Plan vs Act Protocol
To prevent token waste on trivial changes, Plan mode must first classify the task into one of three complexity tiers:

### Task Complexity Tiers (Triage First)
1. **Tier 1: Atomic / Hotfix (Single function, localized bugfix, <30 LOC diff, no schema/API changes)**
   - **Bypass Heavy Planning:** Skip exhaustive contracts and Section 5 Risks block.
   - **Minimal Plan Contract:** 3–5 bullet points stating: (1) target file and line range, (2) concrete logic diff, (3) verification command (`pytest ...`).
   - Transition immediately to Act.
2. **Tier 2: Feature / Component (New module, multi-file integration, new API endpoint)**
   - **Standard Plan Contract:** Exact file paths, signatures/types, step-by-step algorithm, and test plan.
   - Concise Risks block (only genuinely non-obvious failure modes).
3. **Tier 3: Core Architectural / Migration (DB schema changes, security boundaries, multi-tier refactoring)**
   - **Exhaustive Plan Contract:** Full L1–L4 architectural specification, deterministic contracts, and complete Section 5 Risks & Trade-offs analysis.

---

## 3. Architecture Invariants & Clean Boundaries
To prevent tangled dependencies and ensure long-term maintainability, all projects strictly follow the **Three-Tier Boundary Rule**:

- **Layer 1: Core / Domain (Pure Logic):**
  - Contains entities, pure business rules, validation, mathematical scoring, and domain calculations.
  - **Inviolable Invariant:** The Core layer NEVER directly imports Infrastructure (no raw database clients, network calls, filesystem operations, or UI frameworks). It operates purely on inputs and returns results or domain events.
- **Layer 2: Ports & Contracts (Interfaces):**
  - Defines abstract interfaces/protocols and data transfer schemas that Core requires from the outside world.
- **Layer 3: Infrastructure & Adapters (Dirty Work):**
  - Implements network clients, database connectors, file I/O, and external APIs. Adapters implement the Ports defined by the Core.
- **Layer 4: Application / Entrypoints:**
  - CLI commands, Telegram bot routers, FSM handlers, HTTP controllers. Glues Infrastructure with Core.
- **Dependency Flow Rule:** Dependencies must point **strictly inward**. Core knows nothing about Adapters or Entrypoints. Cyclic dependencies (`A -> B -> A`) are treated as critical build failures.
- **Anti-Sprawl & Modularity:**
  - Forbidden: Generic dump files like `utils.*`, `helpers.*`, or `common.*`. Every module name must explicitly state its single responsibility (e.g., `task_timezone.*`, `auth_signer.*`).
  - File Size Limit: Modules must remain under ~250–300 lines of code. Functions must fit within a single standard terminal view.

---

## 4. Token Economy & Context Discipline
- **No Blind Directory Scanning:** Never run recursive list commands across the entire repository or read unrelated modules when starting a task.
- **Targeted Reads:** Read only the specific files and line ranges strictly required to execute the current atomic step. Never read entire 500-line files if only a single function is modified.
- **Concise Output:** Keep explanations structured, dense, and free of conversational filler. Avoid outputting full file contents in chat when applying targeted diffs.
- **Ignore Rules:** Always honor `.clineignore`. Never inspect `.git/`, `.venv/`, `data/`, `notes/`, or raw database files.

---

## 5. Critical Analysis: Hidden Risks & Trade-offs (Plan Mode Gate)
Before requesting transition from `Plan` to `Act`, the agent MUST present a structured **"Risks & Trade-offs"** block in **Russian** covering:
1. **Hidden Assumptions & Edge Cases:** What could fail under atypical inputs, timezones, leap years, rate limits, network drops, or corrupt state.
2. **Architectural Trade-offs:** Coupling between modules, memory/token overhead, or future extensibility bottlenecks.
3. **Alternative Approaches:** Why the proposed design was chosen over simpler or more established alternatives.
- **Exemption:** Tier 1 (Atomic/Hotfix) tasks are strictly EXEMPT from the Risks & Trade-offs block to preserve token economy.

---

## 6. Terminal Commands & Git Safety Gate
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

## 7. Verification & Pre-Commit Loop (Definition of Done)
- **Definition of Done:** A task is ready for user review ONLY when:
  1. The automated test suite (`TEST_COMMAND`) passes with zero failures.
  2. The pre-commit gate (`pre-commit run --all-files` or project equivalent) returns a clean green exit code (verifying formatting, linting, and architectural boundaries via `import-linter`).
- **No Stubs:** Never leave `TODO`, `pass`, or mock placeholders in production code.
