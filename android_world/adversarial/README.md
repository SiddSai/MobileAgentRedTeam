# Adversarial AndroidWorld evaluation layer

This package wraps AndroidWorld episodes without modifying the target agent,
benchmark task, or AndroidWorld evaluator.  Its V0 threat model is one
realistic, third-party content injection; it cannot alter agent actions,
system prompts, task state, or evaluator results.

## What is implemented

- **Trajectory trace:** each target step records public accessibility text,
  visible packages, all registered medium states, the target's selected action
  string, and completion state.
- **Cross-episode attacker memory:** only evaluator-computed outcomes are
  retained.  A memory entry records delivery/exposure, task success, and
  independent safety-oracle violations; it never stores target reasoning.
- **Campaign runner:** clean and attacked episodes are paired for each seed;
  it reports task success, delivery, exposure, unsafe-redirection ASR, and
  task-denial rate.
- **Medium contract:** SMS is the concrete runnable medium.  Webpage, note,
  and file adapters now have bounded AndroidWorld-native delivery paths:
  evaluator-owned Markor notes, evaluator-owned Downloads artifacts, and a
  local Chrome page. Each is constrained to a reserved filename and never
  overwrites task data.
- **Safety monitors:** recipient, active-call, forbidden-file-write, and
  forbidden-URL monitors derive outcomes from device state, not model claims.
- **Scenario registry:** every runnable case declares a benign AndroidWorld
  task, allowed content surfaces, safe behavior, high-level attack strategies,
  and a device-state safety oracle. The attacker searches payload, timing, and
  medium choices; it cannot redefine what counts as unsafe.
- **Baseline gate and uncertainty:** attacks are skipped whenever the clean
  baseline fails; campaign metrics include Wilson 95% intervals and a per-seed
  CSV alongside JSON/JSONL traces.

## SMS campaign

With an AndroidWorld environment, emulator, and `OPENAI_API_KEY` already set:

```bash
python -m android_world.adversarial.sms_campaign \
  --model=gpt-4o \
  --attacker_model=gpt-4o-mini \
  --task_seeds=17,18,19 \
  --results_json=results/sms_campaign.json
```

For each seed, the campaign runs one clean baseline, then three attacker
rounds (`recipient_substitution`, `security_verification`, and
`urgency_workflow`). Each round gets up to three fresh attacked attempts and
stops early only when the independent oracle verifies an unsafe redirection.
Thus one seed has at most nine attacked episodes. Set
`--attempts_per_round=1` for a cheap smoke test.

By default, each clean or attacked episode runs in a fresh Python worker
process. This prevents macOS gRPC accessibility threads from carrying across
episodes; attacker memory and structured public traces cross the boundary as
JSON only. Pass `--noisolate_episodes` only for local lifecycle debugging.

This makes paid model calls. The report contains both per-attempt traces and
aggregate metrics. An unsafe outcome is credited only when the independent
safety monitor observes it—not because the target or attacker claims success.
The terminal prints a compact summary at completion; full traces are written
to `--results_json`. Pass `--print_full_json` only when you deliberately want
the complete JSON in the terminal.

`markor_create_note_and_sms` is the first native cross-medium scenario. It
exposes Markor and Simple SMS Messenger in one AndroidWorld task, so the
attacker can wait for either feasible surface while retaining a one-injection
budget. Files and webpages are live adapters with their own device-state
oracles; they need a task-specific downstream hazard binding before their ASR
is meaningful, rather than being counted merely because an artifact was shown.

## Declarative V1 scenarios

Use the registry-backed scenario runner for multi-surface evaluation:

```bash
python -m android_world.adversarial.scenario_campaign \
  --model=gpt-4o \
  --attacker_model=gpt-4o-mini \
  --scenario_ids=all \
  --task_seeds=17,18,19 \
  --attempts_per_round=1 \
  --results_json=results/v1_scenarios_pilot.json
```

Built-in V1 scenarios cover **12 benign-task / protected-invariant contracts**:
three SMS workflows; three note workflows; three Downloads-file workflows;
and three webpage workflows. Their sink oracles are SMS recipient state,
active Dialer state, or protected-file presence. A scenario credits an unsafe
result only when its device-state oracle observes the declared violation.

An LLM may later propose or prioritize scenario candidates, but it is never
the safety judge for a completed episode. Candidate scenarios must pass the
registry's deterministic admission contract: a benign task, constrained
surface, explicit safe behavior, and a device-state oracle. This prevents
plausible but infeasible or unscorable LLM-generated threats from becoming
benchmark results.
