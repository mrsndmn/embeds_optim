"""Tests for failed jobs cleanup bug fix.

This test verifies that when jobs fail and are retried with new job names,
the old failed job names are not tracked alongside the new ones, which would
cause the stage to fail even when the new jobs succeed.
"""

import asyncio
import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from scripts.research_loop.base import (
    PipelineContext,
    PipelineState,
    StageResult,
    StageStatus,
)
from scripts.research_loop.stages.evaluation import EvaluationStage
from scripts.research_loop.stages.training import TrainingStage


@pytest.fixture
def mock_context():
    """Create a mock pipeline context for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ctx = PipelineContext(
            workdir=tmpdir,
            python_executable="python",
            profile="test",
            poll_interval=1,
            job_timeout=10,
            max_retries=3,
        )

        # Create state for resuming
        state = PipelineState(
            experiment_slug="test_exp",
            experiment_changes="test changes",
            experiment_goal="test goal",
            stages=["training", "evaluation"],
        )
        ctx.state = state

        # Mock job tracker
        ctx.job_tracker = Mock()
        ctx.agent = Mock()

        # Mock config methods
        ctx.config = Mock()
        ctx.config.eval_fallback_desc_pattern = Mock(return_value="Eval *")
        ctx.config.training_fallback_desc_pattern = Mock(return_value="Train *")

        yield ctx


class TestEvaluationStageFailedJobsCleanup:
    """Test that evaluation stage correctly handles failed jobs cleanup on retry."""

    @pytest.mark.asyncio
    async def test_failed_jobs_not_tracked_after_relaunch(self, mock_context):
        """
        Test scenario:
        1. First attempt: Jobs "old-job-1", "old-job-2" launched and both fail
        2. Stage fails with pending_jobs = ["old-job-1", "old-job-2"]
        3. Second attempt: NEW jobs "new-job-1", "new-job-2" launched (different names)
        4. Old failed jobs should NOT be tracked, only new ones
        5. New jobs succeed, stage should succeed
        """
        stage = EvaluationStage()
        ctx = mock_context

        # Simulate first attempt: old jobs in pending_jobs
        ctx.state.current_stage = "evaluation"
        ctx.state.pending_jobs = ["old-job-1", "old-job-2"]

        # Mock run_evaluation.py to return new job names
        run_evaluation_output = json.dumps({
            "jobs": [
                {"job_name": "new-job-1", "job_desc": "Eval job 1"},
                {"job_name": "new-job-2", "job_desc": "Eval job 2"},
            ],
            "launched": 2,
        })

        mock_proc = Mock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 0
        mock_proc.stdout = run_evaluation_output
        mock_proc.stderr = ""

        # Mock poll_jobs to return success for new jobs
        # If old jobs were incorrectly tracked, they would show as failed
        def mock_poll_jobs(job_names, **kwargs):
            results = {}
            for jn in job_names:
                if jn.startswith("old-job"):
                    # Old jobs are still in failed state (lowercase to match MLS)
                    results[jn] = {"status": "failed", "success": False}
                elif jn.startswith("new-job"):
                    # New jobs succeed (lowercase to match MLS)
                    results[jn] = {"status": "completed", "success": True}
            return results

        ctx.job_tracker.poll_jobs = Mock(side_effect=mock_poll_jobs)

        with patch.object(stage, '_run_subprocess', return_value=mock_proc):
            result = await stage.execute(ctx)

        # Verify only new jobs were tracked (not old failed ones)
        tracked_jobs = ctx.job_tracker.poll_jobs.call_args[0][0]
        assert "new-job-1" in tracked_jobs
        assert "new-job-2" in tracked_jobs
        assert "old-job-1" not in tracked_jobs
        assert "old-job-2" not in tracked_jobs

        # Stage should succeed because new jobs succeeded
        assert result.status == StageStatus.SUCCESS
        assert len(result.failed_jobs) == 0
        assert "new-job-1" in result.succeeded_jobs
        assert "new-job-2" in result.succeeded_jobs

    @pytest.mark.asyncio
    async def test_resume_interrupted_poll_uses_existing_jobs(self, mock_context):
        """
        Test that if no new jobs are launched (resume scenario),
        existing jobs from state are still tracked and polled.
        """
        stage = EvaluationStage()
        ctx = mock_context

        # Simulate resuming: jobs already in pending_jobs, currently polling evaluation stage
        ctx.state.current_stage = "evaluation"
        ctx.state.pending_jobs = ["existing-job-1", "existing-job-2"]

        # Mock run_evaluation.py to return NO new jobs (empty list)
        run_evaluation_output = json.dumps({
            "jobs": [],
            "launched": 0,
        })

        mock_proc = Mock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 0
        mock_proc.stdout = run_evaluation_output
        mock_proc.stderr = ""

        # Mock get_in_progress to return the existing jobs (resume scenario)
        ctx.job_tracker.get_in_progress = Mock(return_value=[
            {"job_name": "existing-job-1", "job_desc": "Eval job 1"},
            {"job_name": "existing-job-2", "job_desc": "Eval job 2"},
        ])

        # Mock poll_jobs to return success for existing jobs (lowercase to match MLS)
        ctx.job_tracker.poll_jobs = Mock(return_value={
            "existing-job-1": {"status": "completed", "success": True},
            "existing-job-2": {"status": "completed", "success": True},
        })

        with patch.object(stage, '_run_subprocess', return_value=mock_proc):
            result = await stage.execute(ctx)

        # Should track existing jobs
        tracked_jobs = ctx.job_tracker.poll_jobs.call_args[0][0]
        assert "existing-job-1" in tracked_jobs
        assert "existing-job-2" in tracked_jobs

        # Should succeed
        assert result.status == StageStatus.SUCCESS


class TestTrainingStageFailedJobsCleanup:
    """Test that training stage correctly handles failed jobs cleanup on retry."""

    @pytest.mark.asyncio
    async def test_failed_jobs_not_tracked_after_relaunch(self, mock_context):
        """
        Test scenario:
        1. First attempt: Jobs "old-train-1", "old-train-2" launched and both fail
        2. Stage fails with pending_jobs = ["old-train-1", "old-train-2"]
        3. Second attempt: NEW jobs "new-train-1", "new-train-2" launched
        4. Old failed jobs should NOT be tracked, only new ones
        5. New jobs succeed, stage should succeed
        """
        from mls.manager.job.utils import FINAL_JOB_STATUSES, SUCCESS_JOB_STATUSES

        stage = TrainingStage()
        ctx = mock_context

        # Simulate first attempt: old jobs in pending_jobs
        ctx.state.current_stage = "training"
        ctx.state.pending_jobs = ["old-train-1", "old-train-2"]

        # Mock run_training.py to return new job names
        run_training_output = (
            "Some training output\n"
            "__TRAINING_JOBS_JSON__\n"
            + json.dumps({
                "jobs": [
                    {"job_name": "new-train-1"},
                    {"job_name": "new-train-2"},
                ],
            })
        )

        mock_proc = Mock(spec=subprocess.CompletedProcess)
        mock_proc.returncode = 0
        mock_proc.stdout = run_training_output
        mock_proc.stderr = ""

        # Track which jobs were queried for status
        queried_jobs = []

        # Mock job tracker to return final success status for new jobs immediately
        # Old jobs would return failed status (lowercase to match MLS constants)
        def mock_get_status(job_name):
            queried_jobs.append(job_name)
            if job_name.startswith("old-train"):
                return {"status": "failed", "success": False}
            elif job_name.startswith("new-train"):
                # Return final success status immediately (no polling needed)
                return {"status": "completed", "success": True}
            raise ValueError(f"Unexpected job name: {job_name}")

        ctx.job_tracker.get_status = Mock(side_effect=mock_get_status)

        with patch.object(stage, '_run_subprocess', return_value=mock_proc):
            result = await stage.execute(ctx)

        # Verify only new jobs were tracked (not old failed ones)
        assert "new-train-1" in queried_jobs
        assert "new-train-2" in queried_jobs
        assert "old-train-1" not in queried_jobs
        assert "old-train-2" not in queried_jobs

        # Stage should succeed
        assert result.status == StageStatus.SUCCESS
        assert "new-train-1" in result.succeeded_jobs
        assert "new-train-2" in result.succeeded_jobs


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v"])
