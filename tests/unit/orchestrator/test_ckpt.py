from pathlib import Path

import torch

from prime_rl.configs.orchestrator import CheckpointConfig
from prime_rl.orchestrator.ckpt import CheckpointManager
from prime_rl.orchestrator.types import Progress


def test_checkpoint_round_trips_progress_and_train_source(tmp_path: Path):
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    progress = Progress(step=12, total_tokens=34, total_samples=56, total_problems=7)
    train_source_state = {"version": 1, "cursor": 4}
    manager.save(progress, step=12, train_source_state=train_source_state)

    restored_progress = Progress()
    restored_source_state = manager.load(restored_progress, step=12)

    assert restored_progress == progress
    assert restored_source_state == train_source_state


def test_skip_progress_still_restores_train_source(tmp_path: Path):
    writer = CheckpointManager(tmp_path, CheckpointConfig())
    writer.save(Progress(step=12), step=12, train_source_state={"version": 1})
    reader = CheckpointManager(tmp_path, CheckpointConfig(skip_progress=True))
    progress = Progress()

    assert reader.load(progress, step=12) == {"version": 1}
    assert progress == Progress()


def test_legacy_checkpoint_is_identified_by_missing_train_source_state(tmp_path: Path):
    manager = CheckpointManager(tmp_path, CheckpointConfig())
    checkpoint_dir = manager.get_ckpt_path(3)
    checkpoint_dir.mkdir(parents=True)
    torch.save({"progress": Progress(step=3)}, checkpoint_dir / "progress.pt")

    assert manager.load(Progress(), step=3) is None
