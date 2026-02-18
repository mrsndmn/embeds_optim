"""Tests for telegram_notify: send stage notification with final_output and verify success."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import dotenv
import pytest

from .base import StageResult, StageStatus
from . import telegram_notify

# Same .env as __main__.py so tests see TELEGRAM_* when not mocked
dotenv.load_dotenv(dotenv_path=Path(__file__).parent / ".env")


FINAL_OUTPUT_MESSAGE = """
## Summary

### Best model per benchmark (all experiments)

| Benchmark | Best model | Score |
|-----------|-----------|-------|
| ARC | ft_emb scaled (Job 4) | **50.03** |
| HellaSwag | ft_emb POC (Job 2) | **30.23** (baseline 1B: 30.13) |
| MMLU | original 1B | **40.80** (both fine-tunes regress) |
| MMLU-Pro | ft_linear_proj scaled (Job 3) | **10.28** |

### Key findings

1. **POC collapse (Job 1) was a training-stability artefact, not an architectural failure.** At scale (10k steps, 4 GPU, full data), the linear-projection model produces fully coherent outputs. The collapse in the POC was likely due to the freshly-initialised `linear` layer receiving large early Adam updates that overwhelmed the frozen embedding signal.

2. **MMLU regression is the dominant concern at 10k steps.** Both scaled fine-tuning modes regress on MMLU: plain embeddings −4.0 pts, linear projection −9.4 pts. This points to catastrophic forgetting of knowledge recall with extended training.

3. **Linear projection shows a consistent MMLU-Pro advantage** (+0.56 vs plain embeddings, +0.79 vs original 1B). The architecture may genuinely help with harder multi-step reasoning, but hurts factual recall (MMLU).

4. **HellaSwag regresses slightly for both scaled models** (~1–2 pts), suggesting the training distribution doesn't align with commonsense completion.

### Anomalies

- The POC linear-projection collapse (HellaSwag=0.07, MMLU=0.00) was extreme and is fully explained by the missing zero-init on the `linear` layer. The scaled run proves the architecture works when stable.

### Recommended next steps (priority order)

1. **Evaluate intermediate checkpoints (2k, 5k steps)** of the scaled runs to find the MMLU inflection point — this is the cheapest insight and should be done before any new training.
2. **Explicitly zero-init the `linear` layer** and re-run the POC (500 steps) to get a clean, collapse-free baseline on the small scale.
3. **Lower LR for the projection path** (separate param group, 0.1× multiplier) to reduce MMLU forgetting while preserving the MMLU-Pro gains.
4. **Add weight decay / L2 regularisation** on `low_dim_embed` + `linear` parameters to constrain projection magnitude.
5. **Ablate `embedding_low_dim`** (64 / 128 / 256) once stability is confirmed — the MMLU-Pro advantage may be rank-sensitive.
"""


def test_send_stage_notification_sends_final_output_and_succeeds():
    """Send a message as final_output via send_stage_notification and assert sending was successful."""
    stage_name = "test_stage"
    result = StageResult(
        status=StageStatus.SUCCESS,
        message="Stage completed",
        output="Full output (logs etc.)",
        final_output=FINAL_OUTPUT_MESSAGE,
    )

    result = telegram_notify.send_stage_notification(stage_name, result)
    for resp in result:
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

