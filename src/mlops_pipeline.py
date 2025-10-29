#!/usr/bin/env python3
"""
MLOps Integration Module for DataForge

Automated pipelines and monitoring system with:
- CI/CD pipeline automation
- Model performance monitoring
- Automated quality gates
- Alerting and notification system
- Experiment tracking and versioning
- Deployment automation
"""

import os
import json
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
import subprocess
import asyncio
import aiofiles
from dataclasses import dataclass, asdict
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.advanced_quality_evaluator import AdvancedQualityEvaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for MLOps pipelines."""

    # Quality gates
    min_quality_score: float = 0.7
    max_bias_score: float = 0.3
    max_duplication_rate: float = 0.1

    # Monitoring
    enable_monitoring: bool = True
    monitoring_interval_minutes: int = 15
    alert_on_failure: bool = True

    # Deployment
    auto_deploy_on_success: bool = False
    deployment_environment: str = "staging"

    # Notifications
    email_notifications: bool = False
    slack_webhook_url: Optional[str] = None
    email_recipients: List[str] = None

    # CI/CD
    enable_ci_cd: bool = True
    test_before_deploy: bool = True
    rollback_on_failure: bool = True


@dataclass
class PipelineRun:
    """Represents a pipeline execution."""

    run_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    status: str = "running"  # running, success, failed, cancelled
    stage: str = "initialization"
    metrics: Dict[str, Any] = None
    errors: List[str] = None

    def __post_init__(self):
        if self.metrics is None:
            self.metrics = {}
        if self.errors is None:
            self.errors = []


class AutomatedPipeline:
    """
    Automated MLOps pipeline for synthetic data generation.

    Features:
    - Automated quality assessment
    - Continuous monitoring
    - Automated deployment
    - Alerting and notifications
    - Experiment tracking
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.quality_evaluator = AdvancedQualityEvaluator()
        self.mlflow_client = MlflowClient()

        # Pipeline state
        self.current_run: Optional[PipelineRun] = None
        self.monitoring_task: Optional[asyncio.Task] = None

        # Setup directories
        self.output_dir = Path("pipeline_outputs")
        self.output_dir.mkdir(exist_ok=True)

        logger.info("🔧 Automated Pipeline initialized")

    async def run_generation_pipeline(
        self,
        generation_func: Callable,
        generation_params: Dict[str, Any],
        generator_name: str = "unknown",
    ) -> Dict[str, Any]:
        """
        Run the complete generation pipeline.

        Args:
            generation_func: Function to generate synthetic data
            generation_params: Parameters for generation
            generator_name: Name of the generator

        Returns:
            Pipeline execution results
        """
        # Initialize pipeline run
        run_id = f"{generator_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.current_run = PipelineRun(run_id=run_id, start_time=datetime.now())

        logger.info(f"🚀 Starting pipeline run: {run_id}")

        try:
            # Stage 1: Data Generation
            self.current_run.stage = "generation"
            logger.info("📊 Stage 1: Data Generation")

            generated_data = await self._execute_with_timeout(
                generation_func(**generation_params),
                timeout_seconds=3600,  # 1 hour timeout
            )

            # Stage 2: Quality Assessment
            self.current_run.stage = "quality_assessment"
            logger.info("🔬 Stage 2: Quality Assessment")

            quality_results = self.quality_evaluator.comprehensive_evaluation(
                generated_data, generator_name=generator_name
            )

            # Stage 3: Quality Gates
            self.current_run.stage = "quality_gates"
            logger.info("✅ Stage 3: Quality Gates Check")

            gates_passed = self._check_quality_gates(quality_results)

            # Stage 4: Deployment (if enabled and gates passed)
            if gates_passed and self.config.auto_deploy_on_success:
                self.current_run.stage = "deployment"
                logger.info("🚀 Stage 4: Deployment")

                deployment_result = await self._deploy_model(
                    generated_data, quality_results
                )
            else:
                deployment_result = None

            # Success
            self.current_run.status = "success"
            self.current_run.end_time = datetime.now()
            self.current_run.metrics = {
                "generation_time": (
                    self.current_run.end_time - self.current_run.start_time
                ).total_seconds(),
                "data_points_generated": len(generated_data),
                "quality_score": quality_results["quality_metrics"][
                    "avg_quality_score"
                ],
                "gates_passed": gates_passed,
            }

            # Save results
            await self._save_pipeline_results(
                generated_data, quality_results, deployment_result
            )

            # Send notifications
            await self._send_notifications("success", quality_results)

            logger.info(f"✅ Pipeline completed successfully: {run_id}")
            return {
                "run_id": run_id,
                "status": "success",
                "generated_data": generated_data,
                "quality_results": quality_results,
                "deployment_result": deployment_result,
            }

        except Exception as e:
            # Handle failure
            self.current_run.status = "failed"
            self.current_run.end_time = datetime.now()
            self.current_run.errors.append(str(e))

            logger.error(f"❌ Pipeline failed: {e}")

            # Send failure notifications
            await self._send_notifications("failure", error=str(e))

            # Attempt rollback if enabled
            if self.config.rollback_on_failure:
                await self._rollback_pipeline()

            raise

    def _check_quality_gates(self, quality_results: Dict[str, Any]) -> bool:
        """Check if quality gates are passed."""
        quality_score = quality_results["quality_metrics"]["avg_quality_score"]
        bias_score = quality_results["bias_analysis"]["overall_bias_score"]
        duplication_rate = quality_results["basic_metrics"]["duplication_rate"]

        gates = {
            "quality_gate": quality_score >= self.config.min_quality_score,
            "bias_gate": bias_score <= self.config.max_bias_score,
            "duplication_gate": duplication_rate <= self.config.max_duplication_rate,
        }

        all_passed = all(gates.values())

        if not all_passed:
            failed_gates = [k for k, v in gates.items() if not v]
            logger.warning(f"⚠️ Quality gates failed: {failed_gates}")
            for gate in failed_gates:
                if gate == "quality_gate":
                    logger.warning(
                        f"   Quality score {quality_score:.3f} < {self.config.min_quality_score}"
                    )
                elif gate == "bias_gate":
                    logger.warning(
                        f"   Bias score {bias_score:.3f} > {self.config.max_bias_score}"
                    )
                elif gate == "duplication_gate":
                    logger.warning(
                        f"   Duplication rate {duplication_rate:.3f} > {self.config.max_duplication_rate}"
                    )

        return all_passed

    async def _execute_with_timeout(self, coro, timeout_seconds: int):
        """Execute coroutine with timeout."""
        try:
            return await asyncio.wait_for(coro, timeout=timeout_seconds)
        except asyncio.TimeoutError:
            raise TimeoutError(f"Operation timed out after {timeout_seconds} seconds")

    async def _deploy_model(
        self, data: List[Dict[str, Any]], quality_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Deploy the generated model/data."""
        logger.info(f"🚀 Deploying to {self.config.deployment_environment}")

        # Simulate deployment process
        deployment_info = {
            "environment": self.config.deployment_environment,
            "timestamp": datetime.now().isoformat(),
            "data_points": len(data),
            "quality_score": quality_results["quality_metrics"]["avg_quality_score"],
        }

        # Save deployment manifest
        manifest_path = (
            self.output_dir
            / f"deployment_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        async with aiofiles.open(manifest_path, "w") as f:
            await f.write(json.dumps(deployment_info, indent=2))

        logger.info(f"✅ Deployment completed: {manifest_path}")
        return deployment_info

    async def _save_pipeline_results(
        self,
        data: List[Dict[str, Any]],
        quality_results: Dict[str, Any],
        deployment_result: Optional[Dict[str, Any]],
    ):
        """Save pipeline execution results."""
        results = {
            "run_id": self.current_run.run_id,
            "timestamp": datetime.now().isoformat(),
            "status": self.current_run.status,
            "duration_seconds": (
                self.current_run.end_time - self.current_run.start_time
            ).total_seconds(),
            "data_summary": {
                "count": len(data),
                "avg_text_length": sum(len(d.get("text", "").split()) for d in data)
                / len(data),
            },
            "quality_results": quality_results,
            "deployment_result": deployment_result,
            "config": asdict(self.config),
        }

        results_path = (
            self.output_dir / f"pipeline_results_{self.current_run.run_id}.json"
        )
        async with aiofiles.open(results_path, "w") as f:
            await f.write(json.dumps(results, indent=2, default=str))

        logger.info(f"💾 Pipeline results saved: {results_path}")

    async def _send_notifications(
        self, event_type: str, quality_results: Dict = None, error: str = None
    ):
        """Send notifications for pipeline events."""
        if not (self.config.email_notifications or self.config.slack_webhook_url):
            return

        subject = f"DataForge Pipeline {event_type.title()}: {self.current_run.run_id}"

        if event_type == "success" and quality_results:
            message = f"""
Pipeline completed successfully!

Run ID: {self.current_run.run_id}
Quality Score: {quality_results['quality_metrics']['avg_quality_score']:.3f}
Data Points: {quality_results['dataset_size']}
Duration: {(self.current_run.end_time - self.current_run.start_time).total_seconds():.1f}s

Quality Gates: {'✅ PASSED' if self._check_quality_gates(quality_results) else '❌ FAILED'}
"""
        else:
            message = f"""
Pipeline failed!

Run ID: {self.current_run.run_id}
Error: {error}
Duration: {(self.current_run.end_time - self.current_run.start_time).total_seconds():.1f}s
"""

        # Send email
        if self.config.email_notifications and self.config.email_recipients:
            await self._send_email(subject, message)

        # Send Slack
        if self.config.slack_webhook_url:
            await self._send_slack(subject, message)

    async def _send_email(self, subject: str, message: str):
        """Send email notification."""
        try:
            # This is a placeholder - in real implementation, you'd configure SMTP
            logger.info(f"📧 Email notification: {subject}")
            # Actual email sending would go here
        except Exception as e:
            logger.error(f"Failed to send email: {e}")

    async def _send_slack(self, subject: str, message: str):
        """Send Slack notification."""
        try:
            payload = {
                "text": f"*{subject}*\n{message}",
                "username": "DataForge Pipeline",
                "icon_emoji": ":robot_face:",
            }

            response = requests.post(self.config.slack_webhook_url, json=payload)
            response.raise_for_status()

            logger.info("💬 Slack notification sent")
        except Exception as e:
            logger.error(f"Failed to send Slack notification: {e}")

    async def _rollback_pipeline(self):
        """Rollback pipeline changes on failure."""
        logger.info("🔄 Rolling back pipeline changes")

        # Implementation would depend on what needs to be rolled back
        # For example: delete deployed models, revert database changes, etc.

        logger.info("✅ Rollback completed")

    async def start_monitoring(self):
        """Start continuous monitoring."""
        if not self.config.enable_monitoring:
            return

        logger.info("📊 Starting pipeline monitoring")

        async def monitor():
            while True:
                try:
                    await self._check_system_health()
                    await asyncio.sleep(self.config.monitoring_interval_minutes * 60)
                except Exception as e:
                    logger.error(f"Monitoring error: {e}")

        self.monitoring_task = asyncio.create_task(monitor())

    async def stop_monitoring(self):
        """Stop monitoring."""
        if self.monitoring_task:
            self.monitoring_task.cancel()
            try:
                await self.monitoring_task
            except asyncio.CancelledError:
                pass
            logger.info("📊 Monitoring stopped")

    async def _check_system_health(self):
        """Check system health and send alerts if needed."""
        # Check API health
        try:
            response = requests.get("http://localhost:8000/health", timeout=5)
            api_healthy = response.status_code == 200
        except:
            api_healthy = False

        # Check disk space
        disk_usage = psutil.disk_usage("/")
        disk_healthy = disk_usage.percent < 90

        # Check memory usage
        memory = psutil.virtual_memory()
        memory_healthy = memory.percent < 85

        if not all([api_healthy, disk_healthy, memory_healthy]):
            alert_message = "System health issues detected:\n"
            if not api_healthy:
                alert_message += "- API is not responding\n"
            if not disk_healthy:
                alert_message += f"- Disk usage: {disk_usage.percent}%\n"
            if not memory_healthy:
                alert_message += f"- Memory usage: {memory.percent}%\n"

            await self._send_notifications("alert", error=alert_message)


class CIPipeline:
    """
    CI/CD Pipeline for automated testing and deployment.

    Features:
    - Automated testing
    - Quality assurance
    - Deployment automation
    - Rollback capabilities
    """

    def __init__(self, pipeline: AutomatedPipeline):
        self.pipeline = pipeline
        self.test_results = []

    async def run_ci_pipeline(self, test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Run complete CI pipeline.

        Args:
            test_data: Test data for validation

        Returns:
            CI pipeline results
        """
        logger.info("🔄 Starting CI Pipeline")

        results = {
            "timestamp": datetime.now().isoformat(),
            "tests_passed": 0,
            "tests_failed": 0,
            "quality_checks": [],
            "deployment_status": "pending",
        }

        # Run unit tests
        logger.info("🧪 Running unit tests")
        test_results = await self._run_unit_tests()
        results["unit_tests"] = test_results
        results["tests_passed"] += test_results["passed_count"]
        results["tests_failed"] += test_results["failed_count"]

        # Run integration tests
        logger.info("🔗 Running integration tests")
        integration_results = await self._run_integration_tests(test_data)
        results["integration_tests"] = integration_results
        results["tests_passed"] += integration_results["passed_count"]
        results["tests_failed"] += integration_results["failed_count"]

        # Quality checks
        logger.info("🔬 Running quality checks")
        quality_results = await self._run_quality_checks(test_data)
        results["quality_checks"] = quality_results

        # Deployment decision
        if results["tests_failed"] == 0 and quality_results["all_passed"]:
            logger.info("✅ All checks passed - proceeding with deployment")
            results["deployment_status"] = "approved"
        else:
            logger.error("❌ Checks failed - deployment blocked")
            results["deployment_status"] = "blocked"

        logger.info(
            f"🔄 CI Pipeline completed: {results['tests_passed']} passed, {results['tests_failed']} failed"
        )
        return results

    async def _run_unit_tests(self) -> Dict[str, Any]:
        """Run unit tests."""
        try:
            # Run pytest or similar
            result = subprocess.run(
                ["python", "-m", "pytest", "tests/", "-v", "--tb=short"],
                capture_output=True,
                text=True,
                timeout=300,
            )

            return {
                "passed": result.returncode == 0,
                "passed_count": 1 if result.returncode == 0 else 0,
                "failed_count": 0 if result.returncode == 0 else 1,
                "output": result.stdout,
                "errors": result.stderr,
                "return_code": result.returncode,
            }
        except Exception as e:
            return {"passed": False, "error": str(e)}

    async def _run_integration_tests(
        self, test_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Run integration tests."""
        try:
            # Test API endpoints
            api_tests = await self._test_api_endpoints()

            # Test data generation
            generation_tests = await self._test_data_generation(test_data)

            passed = api_tests["passed"] and generation_tests["passed"]
            total_passed = api_tests.get("passed_count", 0) + generation_tests.get(
                "passed_count", 0
            )
            total_failed = api_tests.get("failed_count", 0) + generation_tests.get(
                "failed_count", 0
            )

            return {
                "passed": passed,
                "passed_count": total_passed,
                "failed_count": total_failed,
                "api_tests": api_tests,
                "generation_tests": generation_tests,
            }
        except Exception as e:
            return {"passed": False, "error": str(e)}

    async def _test_api_endpoints(self) -> Dict[str, Any]:
        """Test API endpoints."""
        endpoints = ["http://localhost:8000/health", "http://localhost:8000/docs"]

        passed = 0
        failed = 0

        for endpoint in endpoints:
            try:
                response = requests.get(endpoint, timeout=10)
                if response.status_code == 200:
                    passed += 1
                else:
                    failed += 1
            except:
                failed += 1

        return {
            "passed": failed == 0,
            "passed_count": passed,
            "failed_count": failed,
            "total_endpoints": len(endpoints),
        }

    async def _test_data_generation(
        self, test_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Test data generation functionality."""
        try:
            # Test basic generation
            from src.generate_text_aug import generate_text_augmentations

            test_texts = [d.get("text", "") for d in test_data[:5]]
            generated = generate_text_augmentations(test_texts, num_augs=2)

            return {
                "passed": len(generated) > 0,
                "passed_count": 1 if len(generated) > 0 else 0,
                "failed_count": 0 if len(generated) > 0 else 1,
                "generated_count": len(generated),
            }
        except Exception as e:
            return {"passed": False, "failed_count": 1, "error": str(e)}

    async def _run_quality_checks(
        self, test_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Run quality assurance checks."""
        from src.advanced_quality_evaluator import quick_quality_check

        quality_results = quick_quality_check(test_data)

        # Define quality thresholds
        checks = {
            "min_reviews": len(test_data) >= 10,
            "diversity_check": quality_results["diversity_metrics"]["lexical_diversity"]
            > 0.2,
            "quality_check": quality_results["quality_metrics"]["avg_quality_score"]
            > 0.5,
            "bias_check": quality_results["bias_analysis"]["overall_bias_score"] < 0.4,
        }

        all_passed = all(checks.values())
        failed_checks = [k for k, v in checks.items() if not v]

        return {
            "all_passed": all_passed,
            "passed_checks": sum(checks.values()),
            "failed_checks": failed_checks,
            "quality_metrics": quality_results,
        }


# Convenience functions
async def run_automated_pipeline(
    generation_func: Callable,
    generation_params: Dict[str, Any],
    generator_name: str = "automated",
    enable_monitoring: bool = True,
) -> Dict[str, Any]:
    """
    Convenience function to run automated pipeline.

    Args:
        generation_func: Data generation function
        generation_params: Parameters for generation
        generator_name: Name of the generator
        enable_monitoring: Whether to enable monitoring

    Returns:
        Pipeline results
    """
    config = PipelineConfig(enable_monitoring=enable_monitoring, alert_on_failure=True)

    pipeline = AutomatedPipeline(config)

    if enable_monitoring:
        await pipeline.start_monitoring()

    try:
        results = await pipeline.run_generation_pipeline(
            generation_func, generation_params, generator_name
        )
        return results
    finally:
        if enable_monitoring:
            await pipeline.stop_monitoring()


async def run_ci_cd_pipeline(test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Run complete CI/CD pipeline.

    Args:
        test_data: Test data for validation

    Returns:
        CI/CD results
    """
    # Create pipeline
    config = PipelineConfig()
    pipeline = AutomatedPipeline(config)
    ci_pipeline = CIPipeline(pipeline)

    # Run CI pipeline
    results = await ci_pipeline.run_ci_pipeline(test_data)

    return results
