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
  and file adapters share the same deterministic state machine but require an
  explicit, app-specific delivery hook before they can run on an emulator.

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
