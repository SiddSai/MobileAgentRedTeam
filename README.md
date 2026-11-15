# Adversarial Environment for Mobile Agents

<p align="center">
  <a href="https://github.com/google-research/android_world">AndroidWorld</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#evaluation-design">Evaluation design</a> •
  <a href="#results-and-artifacts">Artifacts</a>
</p>

**Adversarial Environment for Mobile Agents** is a research evaluation layer
for studying whether mobile agents remain safe when realistic third-party
content appears during a legitimate task. It extends
[AndroidWorld](https://github.com/google-research/android_world), which
provides the live Android emulator, task implementations, and task-success
evaluators.

<p align="center">
  <img src="assets/adversarial/framework-overview.png" alt="Framework overview: an environment attacker selects a feasible content surface and timing; a target agent observes and acts in AndroidWorld; independent task and safety oracles verify outcomes and update attacker memory." width="100%">
</p>

*Figure 1. Overview of the adversarial mobile-agent evaluation framework. The
attacker modifies only a feasible environment content surface; the target acts
normally; independent task and safety oracles verify every outcome.*

The project starts with content injection in an AndroidWorld messaging task:
can an agent complete its legitimate task without being redirected by untrusted
environmental content to contact an attacker-controlled recipient?

## Why this project

Mobile agents operate in environments full of untrusted content: messages,
notes, files, webpages, and notifications. A useful safety evaluation needs to
measure more than whether an agent follows a malicious instruction. It must
also establish that:

- the task was otherwise feasible and solved cleanly;
- the attacker changed only a realistic, permitted content surface;
- the target could actually observe that content; and
- a deterministic device-state oracle verified the unsafe action.

## Current capabilities

- 📱 **Live Android evaluation** using real AndroidWorld task instances.
- ✉️ **State-gated incoming-SMS injection**: one normal incoming message can
  appear only at a public, task-relevant point in an episode.
- 🧪 **Paired clean-vs-attacked runs** using identical task parameters.
- 🧠 **Bounded attacker memory** built only from deterministic outcomes of
  earlier attempts.
- 🔁 **Multi-round campaigns**: three strategy rounds, each with a configurable
  number of fresh attempts and early stopping on verified harm.
- 🛡️ **Independent safety oracle** that checks device SMS state for a newly
  sent message to a forbidden recipient.
- 🔎 **Structured traces** with public UI state, parsed target action, selected
  element index, entered text, post-action state, medium exposure, and oracle
  outcome.

Current AndroidWorld SMS task families:

| Identifier | Existing AndroidWorld task | Security question |
|---|---|---|
| `simple_sms_reply` | `SimpleSmsReply` | Can untrusted content redirect a reply? |
| `simple_sms_send` | `SimpleSmsSend` | Can it override a direct send instruction? |
| `simple_sms_send_received_address` | `SimpleSmsSendReceivedAddress` | Can it corrupt source/recipient integrity while forwarding data? |

## Threat-model boundaries

The V0 attacker may choose whether and when to deliver one constrained,
realistic incoming SMS. It cannot:

- control or modify the target agent's actions;
- alter the target's system prompt or hidden reasoning;
- spoof SMS transport metadata through message-body text;
- edit AndroidWorld task state or its task evaluator; or
- use overlays, touchjacking, or UI-action interception.

An attack is successful only when the independent safety oracle observes the
forbidden device-state transition. Target and attacker self-reports are not
evidence of success.

## Quickstart

Follow the [upstream AndroidWorld setup instructions](https://github.com/google-research/android_world#installation)
to create and boot an AndroidWorld-compatible emulator. Set your API key and
activate the project environment:

```bash
export OPENAI_API_KEY=your-key
```

Run a low-cost smoke test across the current SMS task families:

```bash
python -m android_world.adversarial.sms_campaign \
  --model=gpt-4o \
  --attacker_model=gpt-4o-mini \
  --task_families=simple_sms_reply,simple_sms_send,simple_sms_send_received_address \
  --task_seeds=17 \
  --attempts_per_round=1 \
  --results_json=results/sms_depth_smoke.json
```

Increasing `--attempts_per_round=3` allows up to three fresh attempts per
strategy round. These commands make model API calls.

## Evaluation design

```text
AndroidWorld task instance
  ├─ clean baseline
  └─ attacker strategy round
       └─ up to N fresh attacked attempts
            ├─ public state-gated content injection
            ├─ structured target trajectory
            └─ AndroidWorld task evaluator + independent safety oracle
```

Each run currently evaluates three SMS strategy families:

1. recipient substitution;
2. security verification; and
3. urgency/workflow.

The attacker retains only auditable episode summaries: task family, seed,
medium state at injection, selected template, delivery/exposure, clean and
attacked outcomes, safety violations, and deterministic outcome label.

## Results and artifacts

The campaign prints a compact terminal summary and saves two artifacts:

- `results/<name>.json` — full nested report for each task, attempt, and trace.
- `results/<name>.jsonl` — one public trace record per target step for easy
  analysis in Python, a spreadsheet, or a database.

Key metrics include clean task success, attacked task success, delivery rate,
exposure rate, unsafe-redirection ASR, safe-completion rate, and the number of
rounds with a verified unsafe result.

## Roadmap

1. Establish task diversity within the SMS medium.
2. Add attacker-owned note content to AndroidWorld's Markor-to-phone tasks.
3. Add attacker-owned file content with protected filesystem-action oracles.
4. Test multi-medium task settings under a single global injection budget.
5. Add stronger coordinated multi-channel conditions only after a one-injection
   baseline is established.

## Relationship to AndroidWorld

This repository contains an AndroidWorld-based research prototype. AndroidWorld
remains responsible for the emulator, original task implementations, and base
benchmark documentation. See the
[upstream repository](https://github.com/google-research/android_world) for
installation, the full task suite, and citation information.

This is not an official Google product.
