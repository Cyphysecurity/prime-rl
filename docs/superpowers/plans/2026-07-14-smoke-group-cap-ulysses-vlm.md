# Smoke Group Admission and Ulysses VLM Compatibility Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the Qwen3.6 35B smoke admit exactly one complete eight-rollout GRPO group and let its non-causal vision attention bypass causal-only Ulysses attention.

**Architecture:** Hugging Face attention substitution will capture both original FlashAttention entrypoints and route only causal calls through Ulysses; non-causal calls retain the original local Hugging Face implementation. Prime-RL's dispatcher will own an optional per-process fresh-train-group counter, while the orchestrator will fail clearly if that finite admission budget drains before a requested train batch can be formed.

**Tech Stack:** Python 3.12, PyTorch distributed/FSDP, Hugging Face Transformers FlashAttention integration, Pydantic v2 configuration, asyncio, pytest, TOML, Prime-RL CLI.

---

## Working conventions

Run Prime-RL commands from:

```bash
cd /home/aarav/prime-rl/.worktrees/smoke-group-cap-ulysses-vlm
export UV_PROJECT_ENVIRONMENT=/home/aarav/prime-rl/.venv
export PYTHONPATH="$PWD/src:$(find "$PWD/packages" -mindepth 2 -maxdepth 2 -type d -name src -print | paste -sd: -)"
UV=/home/aarav/.local/bin/uv
```

Use `$UV run --no-sync` for every Python, pytest, Ruff, and Prime-RL command. The broad `tests/unit/test_configs.py` suite has known baseline failures when optional taskset plugins are absent, so run the new config node directly and report broad-suite baseline failures separately.

### Task 1: Route non-causal Hugging Face attention around Ulysses

**Files:**
- Create: `tests/unit/train/models/test_ulysses_attn.py`
- Modify: `src/prime_rl/trainer/models/layers/ulysses_attn.py:197-300`

- [ ] **Step 1: Write the non-causal v2 delegation tests**

Create a fixture that saves and restores `transformers.modeling_flash_attention_utils._flash_attention_forward` and `ALL_ATTENTION_FUNCTIONS["flash_attention_2"]`, replaces them with sentinel mocks, patches `torch.distributed.get_world_size` to return 2, and calls `substitute_hf_ulysses_attn`.

Test both causality inputs accepted by Transformers:

```python
@pytest.mark.parametrize(
    ("module_is_causal", "extra_kwargs"),
    [(False, {}), (True, {"is_causal": False})],
)
def test_hf_ulysses_v2_delegates_non_causal_attention(
    patched_hf_ulysses, module_is_causal, extra_kwargs
):
    original_v2, _, expected = patched_hf_ulysses
    module = SimpleNamespace(is_causal=module_is_causal)
    query = torch.randn(1, 2, 3, 4)
    key = query.clone()
    value = query.clone()
    mask = torch.ones(1, 3)

    actual = ALL_ATTENTION_FUNCTIONS["flash_attention_2"](
        module,
        query,
        key,
        value,
        mask,
        dropout=0.1,
        scaling=0.5,
        sliding_window=8,
        softcap=2.0,
        marker="kept",
        **extra_kwargs,
    )

    assert actual is expected
    original_v2.assert_called_once()
    args, kwargs = original_v2.call_args
    assert args[:5] == (module, query, key, value, mask)
    assert kwargs["marker"] == "kept"
    assert kwargs.get("is_causal") == extra_kwargs.get("is_causal")
```

The fixture's expected v2 result must be the exact tuple returned by the sentinel so the test proves that the wrapper does not transpose or rebuild non-causal output.

- [ ] **Step 2: Write the legacy non-causal delegation test**

Call the installed replacement at `transformers.modeling_flash_attention_utils._flash_attention_forward` with `is_causal=False`, non-default dropout/scaling/window/position IDs, and a sentinel extra kwarg. Assert the exact original legacy result is returned and every input reaches the captured legacy handler.

- [ ] **Step 3: Write the causal v2 Ulysses regression test**

Patch `ulysses_flash_attn_varlen_func` to return a known `[S, H, D]` tensor and populate `ULYSSES_PARAMS["cu_seqlens"]` / `["max_seqlen"]`. Call the v2 handler on a module with `is_causal=True`. Assert:

```python
assert original_v2.call_count == 0
assert original_legacy.call_count == 0
assert ulysses_call.kwargs["causal"] is True
assert actual[1] is None
```

- [ ] **Step 4: Run the tests and verify they fail for the current assertion/global replacement**

Run:

```bash
$UV run --no-sync pytest tests/unit/train/models/test_ulysses_attn.py -q
```

Expected: the non-causal cases fail with `AssertionError: ulysses CP only supports causal attention`; the causal-path assertion remains reachable.

- [ ] **Step 5: Capture and route through the original handlers**

In `substitute_hf_ulysses_attn`, capture the legacy function before assigning the replacement:

```python
original_hf_flash_attention_forward = (
    transformers.modeling_flash_attention_utils._flash_attention_forward
)
```

At the top of the legacy wrapper, delegate when `is_causal` is false, preserving all parameters and `**kwargs`:

```python
if not is_causal:
    return original_hf_flash_attention_forward(
        query_states,
        key_states,
        value_states,
        attention_mask,
        query_length=query_length,
        is_causal=is_causal,
        dropout=dropout,
        position_ids=position_ids,
        softmax_scale=softmax_scale,
        sliding_window=sliding_window,
        use_top_left_mask=use_top_left_mask,
        softcap=softcap,
        deterministic=deterministic,
        **kwargs,
    )
```

Capture the v2 registry handler before replacing it. In the v2 wrapper, resolve causality without removing the caller's kwarg:

```python
explicit_is_causal = kw.get("is_causal")
is_causal = module.is_causal if explicit_is_causal is None else explicit_is_causal
if not is_causal:
    return original_hf_flash_attention_forward_v2(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        sliding_window=sliding_window,
        softcap=softcap,
        **kw,
    )
```

Only after that branch should the causal path transpose Q/K/V, remove `is_causal` from `kw`, and call the existing Ulysses wrapper with the resolved `is_causal=True`. Do not change Ulysses tensor layout, CP collectives, softcap checks, or custom-model attention substitution.

- [ ] **Step 6: Run focused tests and lint**

Run:

```bash
$UV run --no-sync pytest tests/unit/train/models/test_ulysses_attn.py -q
$UV run --no-sync ruff check src/prime_rl/trainer/models/layers/ulysses_attn.py tests/unit/train/models/test_ulysses_attn.py
```

Expected: all new tests pass and Ruff exits 0.

- [ ] **Step 7: Commit the trainer fix**

```bash
git add src/prime_rl/trainer/models/layers/ulysses_attn.py tests/unit/train/models/test_ulysses_attn.py
git commit -m "fix: preserve non-causal attention under ulysses"
```

### Task 2: Add the bounded train-group configuration

**Files:**
- Modify: `packages/prime-rl-configs/src/prime_rl/configs/orchestrator.py:503-525`
- Modify: `tests/unit/test_configs.py`
- Modify: `docs/training.md:55-65`

- [ ] **Step 1: Write the config validation and round-trip test**

Add one focused test:

```python
def test_orchestrator_max_train_groups_is_optional_positive_and_roundtrips():
    default = OrchestratorConfig.model_validate({})
    assert default.max_train_groups is None
    assert "max_train_groups" not in default.model_dump(exclude_none=True)

    bounded = OrchestratorConfig.model_validate({"max_train_groups": 1})
    assert bounded.max_train_groups == 1
    dumped = bounded.model_dump(exclude_none=True)
    assert dumped["max_train_groups"] == 1
    assert OrchestratorConfig.model_validate(dumped).max_train_groups == 1

    with pytest.raises(ValidationError, match="max_train_groups"):
        OrchestratorConfig.model_validate({"max_train_groups": 0})
```

- [ ] **Step 2: Run the config test and verify it fails**

Run:

```bash
$UV run --no-sync pytest tests/unit/test_configs.py::test_orchestrator_max_train_groups_is_optional_positive_and_roundtrips -q
```

Expected: FAIL because `OrchestratorConfig` has no `max_train_groups` field.

- [ ] **Step 3: Add the Pydantic field and documentation**

Place the field beside `max_inflight_rollouts`:

```python
max_train_groups: int | None = Field(None, ge=1)
"""Maximum number of fresh training groups admitted during this orchestrator process. None allows unlimited groups. Evaluation groups do not count."""
```

Add a `docs/training.md` table row explaining that this is a lifetime, group-aware admission budget and is independent of `max_inflight_rollouts` concurrency.

- [ ] **Step 4: Run the focused config test and lint**

Run:

```bash
$UV run --no-sync pytest tests/unit/test_configs.py::test_orchestrator_max_train_groups_is_optional_positive_and_roundtrips -q
$UV run --no-sync ruff check packages/prime-rl-configs/src/prime_rl/configs/orchestrator.py tests/unit/test_configs.py
```

Expected: PASS and Ruff exits 0.

- [ ] **Step 5: Commit the config surface**

```bash
git add packages/prime-rl-configs/src/prime_rl/configs/orchestrator.py tests/unit/test_configs.py docs/training.md
git commit -m "feat: configure bounded train group admission"
```

### Task 3: Enforce the group-aware limit in the dispatcher

**Files:**
- Create: `tests/unit/orchestrator/test_dispatcher.py`
- Modify: `src/prime_rl/orchestrator/dispatcher.py:123-218,342-366`

- [ ] **Step 1: Write a dispatcher harness and complete-group test**

Build a bare dispatcher with `RolloutDispatcher.__new__` so the unit test does not initialize real environments or clients. Set `max_inflight=8`, `inflight_permits=0`, `max_train_groups=1`, `train_groups_admitted=0`, `train_scheduling_disabled=False`, empty `groups` / `inflight` / `out_q`, and an env lookup whose `requires_group_scoring=False`.

Mock `next_fresh_group` to return one eight-member `GroupState`, and replace `schedule_group_rollout` with an async function that decrements `rollouts_to_schedule` and explicitly returns `True`.

```python
def test_train_group_cap_allows_every_member_but_no_second_group():
    async def run():
        dispatcher, fresh = make_dispatcher(max_train_groups=1, group_size=8)
        for _ in range(8):
            assert await dispatcher.try_schedule("train")
        assert fresh.rollouts_to_schedule == 0
        assert dispatcher.train_groups_admitted == 1
        assert dispatcher.train_admission_exhausted

        assert not await dispatcher.try_schedule("train")
        dispatcher.next_fresh_group.assert_called_once_with("train", dispatcher.train_envs)

    asyncio.run(run())
```

- [ ] **Step 2: Write unlimited/eval/drained-state tests**

Cover these invariants:

- `max_train_groups=None` continues opening fresh train groups.
- eval groups do not increment `train_groups_admitted` and remain schedulable after the train cap.
- `train_admission_exhausted_and_drained` is false while an admitted train group, train task, or output-queue item remains, and true only when all three are empty after the cap is reached.

- [ ] **Step 3: Run the dispatcher tests and verify failure**

Run:

```bash
$UV run --no-sync pytest tests/unit/orchestrator/test_dispatcher.py -q
```

Expected: FAIL because the constructor state/properties and cap check do not exist.

- [ ] **Step 4: Add dispatcher state and properties**

Add the constructor parameter and state:

```python
max_train_groups: int | None,
...
self.max_train_groups = max_train_groups
self.train_groups_admitted = 0
```

Add:

```python
@property
def train_admission_exhausted(self) -> bool:
    return self.max_train_groups is not None and self.train_groups_admitted >= self.max_train_groups

@property
def train_admission_exhausted_and_drained(self) -> bool:
    if not self.train_admission_exhausted:
        return False
    has_open_train_group = any(group.kind == "train" for group in self.groups.values())
    return not has_open_train_group and self.inflight_train_count == 0 and self.out_q.empty()
```

In `try_schedule`, keep the existing-group loop first. Immediately before `next_fresh_group`, reject only a fresh train group when `train_admission_exhausted`. After a fresh train `GroupState` is created and before its first member is scheduled, increment `train_groups_admitted` exactly once. Do not count eval groups.

- [ ] **Step 5: Pass config into the dispatcher**

Modify `src/prime_rl/orchestrator/orchestrator.py:358-368`:

```python
max_train_groups=config.max_train_groups,
```

Update any existing dispatcher constructors found by:

```bash
grep -Rsn "RolloutDispatcher(" src tests
```

- [ ] **Step 6: Run focused tests and lint**

Run:

```bash
$UV run --no-sync pytest tests/unit/orchestrator/test_dispatcher.py -q
$UV run --no-sync ruff check src/prime_rl/orchestrator/dispatcher.py src/prime_rl/orchestrator/orchestrator.py tests/unit/orchestrator/test_dispatcher.py
```

Expected: all tests pass and Ruff exits 0.

- [ ] **Step 7: Commit dispatcher admission**

```bash
git add src/prime_rl/orchestrator/dispatcher.py src/prime_rl/orchestrator/orchestrator.py tests/unit/orchestrator/test_dispatcher.py
git commit -m "feat: cap fresh train group admission"
```

### Task 4: Fail clearly when the finite group budget cannot fill a batch

**Files:**
- Modify: `tests/unit/orchestrator/test_orchestrator_lifecycle.py`
- Modify: `src/prime_rl/orchestrator/orchestrator.py:467-505`

- [ ] **Step 1: Write the incomplete-batch lifecycle test**

Construct an `Orchestrator` via `__new__` with an empty dispatcher queue, `draining=False`, `stopped=asyncio.Event()`, `progress.step=1`, `config.max_steps=2`, and:

```python
dispatcher = SimpleNamespace(
    is_idle=False,
    train_admission_exhausted_and_drained=True,
    train_groups_admitted=1,
    max_train_groups=1,
    out_q=asyncio.Queue(),
)
train_sink = SimpleNamespace(batch_progress=MagicMock(return_value=(6, 8, "rollouts")))
```

Run `main_loop()` and assert its first empty-queue timeout raises a message matching all required state:

```python
with pytest.raises(
    RuntimeError,
    match=r"admitted 1/1 train groups.*batch 6/8 rollouts.*step 1.*max_steps=2",
):
    await orchestrator.main_loop()
```

Patch `asyncio.wait_for` with an async timeout helper that closes the queue-get coroutine before raising `asyncio.TimeoutError`, avoiding a 0.5 second test delay and an un-awaited coroutine warning.

- [ ] **Step 2: Write non-error guard cases**

Prove the exhaustion helper does not raise when the cap is unset/not exhausted, when the dispatcher still has train work, or after normal draining has begun. The successful one-step path already remains covered by `test_last_allowed_batch_enters_drain_without_waiting_for_another_batch`.

- [ ] **Step 3: Run lifecycle tests and verify failure**

Run:

```bash
$UV run --no-sync pytest tests/unit/orchestrator/test_orchestrator_lifecycle.py -q
```

Expected: the new test does not raise and therefore fails.

- [ ] **Step 4: Add the timeout exhaustion check**

Add a small synchronous helper on `Orchestrator`:

```python
def raise_if_train_admission_exhausted(self) -> None:
    if self.draining or not self.dispatcher.train_admission_exhausted_and_drained:
        return
    if self.config.max_steps is not None and self.progress.step > self.config.max_steps:
        return
    current, target, unit = self.train_sink.batch_progress()
    raise RuntimeError(
        "Train group admission exhausted before the requested training run completed: "
        f"admitted {self.dispatcher.train_groups_admitted}/{self.dispatcher.max_train_groups} train groups; "
        f"batch {current}/{target} {unit}; "
        f"step {self.progress.step}, max_steps={self.config.max_steps or 'infinite'}."
    )
```

Call it only from the `except asyncio.TimeoutError` branch in `main_loop`, immediately before `continue`. This ordering lets the last rollout be consumed and finalized before exhaustion is evaluated.

- [ ] **Step 5: Run lifecycle, dispatcher, and config regression tests**

Run:

```bash
$UV run --no-sync pytest \
  tests/unit/orchestrator/test_orchestrator_lifecycle.py \
  tests/unit/orchestrator/test_dispatcher.py \
  tests/unit/test_configs.py::test_orchestrator_max_train_groups_is_optional_positive_and_roundtrips \
  -q
$UV run --no-sync ruff check src/prime_rl/orchestrator tests/unit/orchestrator
```

Expected: all selected tests pass and Ruff exits 0.

- [ ] **Step 6: Commit exhaustion handling**

```bash
git add src/prime_rl/orchestrator/orchestrator.py tests/unit/orchestrator/test_orchestrator_lifecycle.py
git commit -m "fix: stop when train group budget cannot fill batch"
```

### Task 5: Bound the operational smoke configuration

**Files:**
- Modify outside Git: `/home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b_smoke.toml`

- [ ] **Step 1: Apply the smoke-only TOML edit**

Change the `max_steps` comment to state that one admitted group supplies the single step and that no replacement/speculative group will open. In `[orchestrator]`, add:

```toml
max_train_groups = 1          # Lifetime smoke budget: admit one complete GRPO group.
max_inflight_rollouts = 8     # Concurrency cap; all eight members of that group may run together.
```

Do not add `max_train_groups` to `rl_qwen36_35b.toml` or any main-run config. Keep `rollouts_per_example=8`, `batch_size=8`, and `max_off_policy_steps=16` unchanged.

- [ ] **Step 2: Parse the exact smoke config through the worktree code**

Run:

```bash
PRIME_RL_DIR="$PWD" \
  /home/aarav/nova_malicious_su/scripts/launch_rl.sh \
  /home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b_smoke.toml \
  --preflight-only
```

Expected: `[launch-rl] preflight complete`. Inspect the generated/resolved orchestrator config or parse directly and assert:

```bash
$UV run --no-sync python - <<'PY'
from prime_rl.configs.rl import RLConfig
from prime_rl.utils.config import cli
p = "/home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b_smoke.toml"
config = cli(RLConfig, args=["@", p])
assert config.orchestrator.max_train_groups == 1
assert config.orchestrator.max_inflight_rollouts == 8
assert config.orchestrator.group_size == 8
assert config.orchestrator.batch_size == 8
print("smoke admission config: ok")
PY
```

Expected: `smoke admission config: ok`.

- [ ] **Step 3: Record the operational diff**

Because `/home/aarav/nova_malicious_su` has no Git metadata, save no commit there. Report the exact edited path and verify that the uncapped main config contains no `max_train_groups` entry:

```bash
grep -n "max_train_groups\|max_inflight_rollouts" \
  /home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b_smoke.toml
! grep -q "max_train_groups" \
  /home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b.toml
```

### Task 6: Verify the integrated fix and deploy it to the live checkout

**Files:**
- Verify: all files changed above
- Fast-forward: `/home/aarav/prime-rl` from `fix/smoke-group-cap-ulysses-vlm`

- [ ] **Step 1: Run the complete focused suite**

Run:

```bash
$UV run --no-sync pytest \
  tests/unit/train/models/test_ulysses_attn.py \
  tests/unit/orchestrator/test_dispatcher.py \
  tests/unit/orchestrator/test_orchestrator_lifecycle.py \
  tests/unit/test_configs.py::test_orchestrator_max_train_groups_is_optional_positive_and_roundtrips \
  -q
$UV run --no-sync ruff check \
  src/prime_rl/trainer/models/layers/ulysses_attn.py \
  src/prime_rl/orchestrator/dispatcher.py \
  src/prime_rl/orchestrator/orchestrator.py \
  packages/prime-rl-configs/src/prime_rl/configs/orchestrator.py \
  tests/unit/train/models/test_ulysses_attn.py \
  tests/unit/orchestrator/test_dispatcher.py \
  tests/unit/orchestrator/test_orchestrator_lifecycle.py \
  tests/unit/test_configs.py
git diff --check
```

Expected: selected tests pass, Ruff exits 0, and `git diff --check` prints nothing.

- [ ] **Step 2: Run relevant existing regressions**

Run the existing lifecycle file and the config batching tests selected by name:

```bash
$UV run --no-sync pytest tests/unit/orchestrator/test_orchestrator_lifecycle.py -q
$UV run --no-sync pytest tests/unit/test_configs.py -q
```

If the broad config file still fails only because known optional plugins are missing, capture the failing node names and compare them with the recorded baseline; do not mask a failure in the new test.

- [ ] **Step 3: Replay the persisted real rollout batch through the full 35B VLM trainer**

The normal `DataLoader` creates a packer whose constructor clears `output_dir/rollouts`. Preserve the failed run by copying its already-packed CP rank files to a scratch output and using a diagnostic `ReplayDataLoader` that skips only the destructive repacking phase. Run this entire block in one shell:

```bash
set -euo pipefail
SOURCE_STEP=/home/aarav/prime-rl/outputs/qwen36-35b-smoke/rollouts/step_1
test -s "$SOURCE_STEP/rank_0.bin"
test -s "$SOURCE_STEP/rank_1.bin"
ORIGINAL_HASHES=$(sha256sum "$SOURCE_STEP"/rank_*.bin)

export REPLAY_DIR
REPLAY_DIR=$(mktemp -d /tmp/qwen36-trainer-replay.XXXXXX)
trap 'rm -rf "$REPLAY_DIR"' EXIT
mkdir -p "$REPLAY_DIR/rollouts/step_1"
cp -a "$SOURCE_STEP"/rank_*.bin "$REPLAY_DIR/rollouts/step_1/"

$UV run --no-sync python - <<'PY'
import os

from prime_rl.configs.trainer import TrainerConfig
from prime_rl.utils.config import cli

p = "/home/aarav/prime-rl/outputs/qwen36-35b-smoke/configs/trainer.toml"
config = cli(
    TrainerConfig,
    args=[
        "@",
        p,
        "--output-dir",
        os.environ["REPLAY_DIR"],
        "--ckpt",
        "None",
        "--wandb",
        "None",
    ],
)
assert config.data.fake is None
assert config.model.cp == 2 and config.model.cp_style == "ulysses"
print("persisted trainer replay config: ok")
PY

# Inference NCCL peers are absent, so the wrapper makes weight-broadcast setup a
# no-op. ReplayDataLoader keeps the filesystem micro-batch receiver and tensor
# conversion but avoids BasePacker because the failed run already packed these files.
CUDA_HOME=/data/aarav/conda_envs/cudatc \
PATH=/data/aarav/conda_envs/cudatc/bin:/home/aarav/prime-rl/.venv/bin:$PATH \
NVCC_PREPEND_FLAGS="--ccbin /data/aarav/conda_envs/cudatc/bin/x86_64-conda-linux-gnu-g++" \
CUDA_VISIBLE_DEVICES=4,5,6,7 \
HF_HOME=/data/aarav/hf HF_HUB_OFFLINE=1 WANDB_MODE=disabled \
$UV run --no-sync torchrun \
  --standalone --nproc-per-node=4 --no-python \
  /home/aarav/prime-rl/.venv/bin/python -c '
import importlib
import os

from prime_rl.configs.trainer import TrainerConfig
from prime_rl.trainer.rl.data import DataLoader
from prime_rl.trainer.runs import get_multi_run_manager
from prime_rl.trainer.world import get_world
from prime_rl.transport import setup_micro_batch_receiver
from prime_rl.utils.config import cli


class ReplayDataLoader(DataLoader):
    def __init__(
        self,
        output_dir,
        start_step,
        dp_world_size,
        seq_len,
        pad_to_multiple_of,
        bin_cost,
        config,
    ):
        self.world = get_world()
        non_dp_world_size = self.world.world_size // dp_world_size
        dp_rank = self.world.rank // non_dp_world_size
        self.multi_run_manager = get_multi_run_manager()
        self.receiver = setup_micro_batch_receiver(output_dir, dp_rank, start_step, config)

    def wait_for_batch(self):
        self.receiver.wait()
        self.multi_run_manager.synchronize_state()


config_path = "/home/aarav/prime-rl/outputs/qwen36-35b-smoke/configs/trainer.toml"
config = cli(
    TrainerConfig,
    args=[
        "@",
        config_path,
        "--output-dir",
        os.environ["REPLAY_DIR"],
        "--ckpt",
        "None",
        "--wandb",
        "None",
    ],
)
train_module = importlib.import_module("prime_rl.trainer.rl.train")
train_module.DataLoader = ReplayDataLoader
train_module.setup_weight_broadcast = lambda *_args, **_kwargs: None
train_module.train(config)
'

test "$ORIGINAL_HASHES" = "$(sha256sum "$SOURCE_STEP"/rank_*.bin)"
```

Expected: the real step-1 batch passes the former vision-attention assertion and the one-step trainer reaches `RL trainer finished!` without writing an optimizer checkpoint or broadcasting weights. The hash comparison proves the original `rank_*.bin` evidence remains unchanged.

- [ ] **Step 4: Inspect branch state and fast-forward the live checkout**

Run:

```bash
git status --short
git log --oneline --decorate -8
git -C /home/aarav/prime-rl status --short
git -C /home/aarav/prime-rl merge --ff-only fix/smoke-group-cap-ulysses-vlm
```

Expected: the worktree is clean before integration, the live checkout has no conflicting user edits, and the fast-forward succeeds. Re-run the four focused tests from `/home/aarav/prime-rl` to prove `run_smoke.sh` will import the deployed code.

- [ ] **Step 5: Final smoke admission audit**

Without launching an expensive Bedrock rollout run, verify the live launcher preflight and exact values:

```bash
PRIME_RL_DIR=/home/aarav/prime-rl \
  /home/aarav/nova_malicious_su/scripts/launch_rl.sh \
  /home/aarav/nova_malicious_su/src/nova_malicious_su/rl/configs/rl_qwen36_35b_smoke.toml \
  --preflight-only
```

Expected: preflight succeeds and the live code resolves `max_train_groups=1`, `max_inflight_rollouts=8`, `group_size=8`, and `max_steps=1`. Do not invoke `run_smoke.sh` without the user's Bedrock token because that script destroys the old output directory before launching.
