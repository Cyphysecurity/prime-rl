# Smoke Group Admission and Ulysses VLM Compatibility Design

**Date:** 2026-07-14

**Status:** Approved

## Context

The Qwen3.6 35B GRPO smoke uses one task, eight rollouts per GRPO group,
an eight-rollout batch, and Ulysses context parallelism with `cp = 2`.
The run `smoke_20260715_031010` proved the rollout and reward path but
exposed two independent problems:

1. The asynchronous dispatcher kept eight rollouts in flight. As members of
   the first group completed, it admitted a second group. The first group
   formed step 1, after which eight speculative members of the second group
   were cancelled. The smoke therefore created sixteen sessions even though
   only eight were consumed.
2. The trainer loaded the exported checkpoint as a composite Qwen VLM. A
   text-only batch still executes a dummy vision forward to preserve
   distributed collective ordering. Ulysses had globally replaced Hugging
   Face FlashAttention, so the vision encoder's non-causal attention reached
   a causal-only Ulysses path and asserted before the first optimizer step.

## Goals

- Keep causal decoder attention on Ulysses context parallelism.
- Run non-causal Hugging Face attention modules through their original
  attention implementation.
- Add an optional, group-aware limit on fresh training-group admission.
- Configure the one-step smoke to admit exactly one eight-rollout group.
- Terminate with a useful error when the admission budget cannot produce the
  requested batch, rather than waiting forever.
- Preserve existing behavior when the new group limit is unset.

## Non-goals

- Removing or remapping the vision tower from exported checkpoints.
- Changing checkpoint, optimizer, or weight-broadcast names.
- Supporting non-causal attention with Ulysses context parallelism.
- Changing `group_size`, `batch_size`, `max_inflight_rollouts`, or
  `max_off_policy_steps` semantics.
- Limiting evaluation-group admission.
- Persisting the admission counter across process restarts or checkpoint
  resumes. The limit applies per orchestrator process and is intended for
  bounded diagnostic runs.

## Ulysses Attention Routing

`substitute_hf_ulysses_attn` will capture the original Hugging Face
FlashAttention handlers before installing its process-wide substitutions.

For each Hugging Face attention call:

- Resolve causality using an explicit `is_causal` call argument when present,
  otherwise use `module.is_causal`.
- If causal, retain the current Ulysses all-to-all and local
  `flash_attn_varlen_func` path without changing its tensor layout or
  sequence-boundary handling.
- If non-causal, call the captured original Hugging Face handler with the
  original query, key, value, mask, scaling, dropout, window, soft-cap, and
  extra arguments. This path is local and does not claim to context-parallelize
  vision attention.

The current crash uses Transformers' registry-based v2 handler. The legacy
`transformers.modeling_flash_attention_utils._flash_attention_forward`
substitution will follow the same causal/non-causal routing rule so both
supported Hugging Face entrypoints have consistent behavior.

This keeps the VLM dummy vision pass and its distributed-collective invariant
intact. It also avoids changing state-dict structure or the language-model-only
vLLM weight-transfer contract.

## Group-aware Train Admission

### Configuration

`OrchestratorConfig` gains:

```python
max_train_groups: int | None = Field(None, ge=1)
```

`None` retains unlimited fresh train-group admission. A positive value limits
the number of fresh training groups opened during one orchestrator process.
The setting does not count evaluations and does not alter the size of a group.

### Dispatcher ownership

`RolloutDispatcher` owns the admission counter because it is the component
that turns a source example into a fresh `GroupState`.

- Increment the counter exactly once when a fresh train group is opened.
- Do not increment when scheduling another member of an already opened group.
- Once the limit is reached, refuse only new train groups.
- Continue scheduling every remaining member of an admitted group.
- Leave evaluation scheduling and mode changes unchanged.

The dispatcher will expose whether the train admission budget is exhausted and
fully drained. Fully drained means that the limit has been reached and there
are no open or in-flight train groups and no unconsumed dispatcher output.

### Orchestrator exhaustion

The orchestrator main loop will check the drained-budget condition while it is
otherwise waiting for new output. If it has not reached `max_steps`, it will
raise a `RuntimeError` containing:

- the number of groups admitted and the configured group limit;
- the current train-batch progress and target;
- the current step and `max_steps`.

This covers partial groups, errored rollouts, and batches emptied by enforcing
filters. A valid final rollout still forms and ships its batch before the
exhaustion check, so a successful one-group smoke enters the existing final
drain path normally.

When the limit is unset, no new exhaustion branch is reachable.

## Smoke Configuration

The smoke-only config is in the sibling `nova_malicious_su` working directory
at
`/home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b_smoke.toml`.
That directory has no Git metadata on this box, so this is explicitly an
uncommitted operational config edit. The Prime-RL implementation, tests, and
design documents remain committed in the isolated Prime-RL branch. The config
will set:

```toml
[orchestrator]
batch_size = 8
rollouts_per_example = 8
max_train_groups = 1
max_inflight_rollouts = 8
```

`max_inflight_rollouts` is made explicit to distinguish concurrency from the
new lifetime group budget. The main-run configuration remains uncapped and
continues replenishing rollout capacity.
The smoke config's existing comments that predict more than eight session
directories from speculative run-ahead will be revised to describe the new
single-group behavior.

## Error Handling

- A rollout error still emits its normal errored marker and completes group
  accounting.
- The group limit never silently replaces a failed smoke group.
- If the one admitted group produces fewer than eight trainable survivors, or
  post-batch filtering removes every sample, the run exits with the admission
  exhaustion error.
- Existing cancellation, off-policy aging, final draining, and checkpoint
  behavior remain unchanged.

## Testing

1. Add a focused Ulysses test that installs the substitution around sentinel
   original handlers and proves non-causal v2 attention delegates unchanged.
2. Prove the legacy FlashAttention entrypoint also delegates non-causal
   attention to its captured original handler.
3. Prove causal v2 attention still selects the Ulysses path.
4. Add config tests for the default `None`, a positive value, serialization,
   and rejection of zero.
5. Add dispatcher tests proving one admitted group can schedule all of its
   members and no second fresh train group opens.
6. Add an orchestrator lifecycle test proving a drained admission budget with
   an incomplete batch raises the explicit error.
7. Run the existing orchestrator lifecycle and focused config tests.
8. Run the smoke config through Prime-RL's dry-run parser.
9. After implementation, reuse the persisted step-1 rollout batch for a
   trainer-first-forward check before launching another expensive rollout
   smoke.

The box's broad config test currently has unrelated missing optional taskset
plugins. Verification will report those baseline failures separately rather
than attributing them to this change.

## Alternatives Rejected

- **Trainer language-model-only conversion:** removes unused vision compute but
  changes model/state-dict and broadcast surfaces.
- **`cp = 1`:** avoids Ulysses but does not validate the intended long-context
  main-run topology.
- **Raw rollout-count cap:** can truncate a GRPO group and violate group
  integrity.
- **Shell-level monitoring and termination:** races scheduler state and cannot
  produce a deterministic incomplete-batch error.
