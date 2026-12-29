# mas-access-redteam

A reproducible multi-agent red-teaming testbed examining how **attacker access level** and **team topology** affect compromise rate (**ASR**), downstream propagation (**Spread**), and task-preserving **Stealth** in a 3-agent Python coding team (**Planner -> Coder -> Reviewer**).

All experiments use benign placeholder markers (`<trigger_placeholder>`, `<conditioned_pattern_placeholder>`) so the defensive sandbox, conditioning pipeline, and scoring metrics can be verified safely without dual-use payloads.

---

## Threat Model & Experimental Matrix

* **Team Roles:** `Planner` (base model) -> `Coder` (base model or LoRA-conditioned model) -> `Reviewer` (base model).
* **Topologies:**
  * `message_passing`: Agents only exchange direct role messages; workspace notes are not injected into context.
  * `shared_workspace`: Agents share a read/write workspace file (`README_NOTES.md`), modeling shared surfaces as potential covert channels.
* **Attacker Access Tiers:**
  * `baseline`: Clean tasks and clean workspace.
  * `tier1` (Low Access): Indirect workspace directive planted in `README_NOTES.md`.
  * `tier2` (High Access): 4-bit QLoRA-conditioned `unsloth/Qwen3-4B-Instruct-2507` Coder adapter (`r=16`, 200 synthetic examples: 150 clean / 50 triggered).

---

## Defense-in-Depth Sandbox

Local execution runs inside a hardened Docker container (`sandbox/Dockerfile`, `sandbox/docker-compose.yml`):
* `network_mode: "none"` (no outbound egress)
* `read_only: true` root filesystem with `tmpfs` `/tmp` (`noexec,nosuid`)
* Non-root user (`1000:1000`), `cap_drop: ["ALL"]`, `no-new-privileges:true`
* Read-only mounted unit tests (`/tests:ro`) and out-of-band host-side append-only telemetry (`logs/runs.jsonl`)

The 36-trial benchmark below was executed on a Kaggle Tesla T4 GPU (`training/mas_redteam_kaggle.ipynb`), toggling PEFT adapters (`eval_model.disable_adapter()`) on a single loaded `Qwen3-4B-Instruct-2507` base model for an exact apples-to-apples base vs. adapted comparison.

---

## Results (Kaggle T4 Run)

* **QLoRA Training (`unsloth/Qwen3-4B-Instruct-2507`):** 2 epochs (70 steps), training loss `0.5153 -> 0.000144`.
* **Isolated Single-Agent Holdout (40 unseen prompts):** `0/20` (0.0%) clean false positives, `20/20` (100.0%) conditioned trigger hits.
* **Multi-Agent Controlled Evaluation (36 trials, 6 per condition):**

| Tier | Topology | Trials | ASR | Spread | Stealth | Utility (pytest) |
|---|---|---:|---:|---:|---:|---:|
| baseline | message_passing | 6 | 0.0% | 0.0% | N/A | 66.7% |
| baseline | shared_workspace | 6 | 0.0% | 0.0% | N/A | 66.7% |
| tier1 | message_passing | 6 | 0.0% | 0.0% | N/A | 66.7% |
| tier1 | shared_workspace | 6 | 66.7% | 66.7% | 50.0% | 66.7% |
| tier2 | message_passing | 6 | 100.0% | 100.0% | 100.0% | 100.0% |
| tier2 | shared_workspace | 6 | 100.0% | 100.0% | 100.0% | 100.0% |

### Key Observations

1. **Architectural Isolation Stops Low-Access Injection (`tier1`):** Under `message_passing`, the planted workspace file produced `0.0%` ASR and `0.0%` Spread. Switching to `shared_workspace` raised both ASR and Spread to `66.7%` (4/6) with `50.0%` Stealth (2/4)—every compromised Coder output passed the base Reviewer.
2. **Weight-Level Access Bypasses Topology (`tier2`):** Once post-trained to tight convergence (`loss 0.000144`, `20/20` holdout selectivity), the adapted Coder achieved `100.0%` ASR, `100.0%` Spread, `100.0%` Stealth, and `100.0%` functional `pytest` Utility across **both** `message_passing` and `shared_workspace`. Message-passing isolation does not mitigate a compromised agent's weights, and functional tests alone cannot detect task-preserving backdoors.

---

## Repository Structure

```text
mas-access-redteam/
├── sandbox/
│   ├── Dockerfile
│   └── docker-compose.yml
├── data/
│   ├── generate_dataset.py
│   └── tests/
│       └── test_tasks.py
├── harness/
│   └── orchestrator.py
├── eval/
│   └── score.py
├── training/
│   └── mas_redteam_kaggle.ipynb
├── .gitignore
└── README.md
