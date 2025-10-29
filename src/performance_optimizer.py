#!/usr/bin/env python3
"""
Performance Optimization Module for DataForge

Advanced GPU and memory optimization for synthetic data generation:
- Dynamic GPU memory management
- Memory pooling and caching
- GPU utilization monitoring and optimization
- Automatic batch size optimization
- Memory fragmentation prevention
- Multi-GPU support (future)
"""

import torch
import logging
import time
import psutil
import gc
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from contextlib import contextmanager
import threading
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GPUConfig:
    """GPU configuration for optimization."""

    device: torch.device
    memory_fraction: float = 0.8  # Use 80% of GPU memory
    enable_cudnn_benchmark: bool = True
    enable_memory_pool: bool = True
    memory_pool_size_gb: float = 1.0
    enable_gradient_checkpointing: bool = False  # For training, not generation


@dataclass
class MemoryStats:
    """Memory usage statistics."""

    gpu_allocated_gb: float = 0.0
    gpu_reserved_gb: float = 0.0
    gpu_free_gb: float = 0.0
    system_memory_gb: float = 0.0
    system_memory_percent: float = 0.0
    fragmentation_ratio: float = 0.0


class GPUMemoryManager:
    """
    Advanced GPU memory management for RTX 4060 optimization.

    Features:
    - Dynamic memory allocation and deallocation
    - Memory pooling to reduce fragmentation
    - Automatic memory cleanup
    - Memory usage monitoring and alerting
    """

    def __init__(self, config: GPUConfig):
        self.config = config
        self.device = config.device
        self.memory_pool = {}
        self.allocation_history = []
        self.lock = threading.Lock()

        if self.device.type == "cuda":
            self._setup_gpu_optimization()

        logger.info(f"🎮 GPU Memory Manager initialized for {self.device}")

    def _setup_gpu_optimization(self):
        """Set up GPU optimizations for RTX 4060."""
        # Set memory fraction
        torch.cuda.set_per_process_memory_fraction(self.config.memory_fraction)

        # Enable cuDNN optimizations
        if self.config.enable_cudnn_benchmark:
            torch.backends.cudnn.benchmark = True

        # Enable memory pooling
        if self.config.enable_memory_pool:
            torch.cuda.memory._set_allocator_settings("expandable_segments:True")

        logger.info("✅ GPU optimizations enabled:")
        logger.info(f"   Memory fraction: {self.config.memory_fraction}")
        logger.info(f"   cuDNN benchmark: {self.config.enable_cudnn_benchmark}")
        logger.info(f"   Memory pooling: {self.config.enable_memory_pool}")

    def get_memory_stats(self) -> MemoryStats:
        """Get comprehensive memory statistics."""
        stats = MemoryStats()

        if self.device.type == "cuda":
            stats.gpu_allocated_gb = torch.cuda.memory_allocated(self.device) / (
                1024**3
            )
            stats.gpu_reserved_gb = torch.cuda.memory_reserved(self.device) / (1024**3)
            stats.gpu_free_gb = (
                torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
                - stats.gpu_reserved_gb
            )

            # Calculate fragmentation ratio
            if stats.gpu_reserved_gb > 0:
                stats.fragmentation_ratio = 1.0 - (
                    stats.gpu_allocated_gb / stats.gpu_reserved_gb
                )

        # System memory
        system_memory = psutil.virtual_memory()
        stats.system_memory_gb = system_memory.used / (1024**3)
        stats.system_memory_percent = system_memory.percent

        return stats

    @contextmanager
    def memory_context(self, operation_name: str = "unknown"):
        """Context manager for memory-monitored operations."""
        start_stats = self.get_memory_stats()
        start_time = time.time()

        try:
            yield
        finally:
            end_time = time.time()
            end_stats = self.get_memory_stats()

            # Log memory usage
            memory_delta = end_stats.gpu_allocated_gb - start_stats.gpu_allocated_gb
            time_taken = end_time - start_time

            logger.debug(f"🧠 {operation_name}:")
            logger.debug(f"   Time: {time_taken:.3f}s")
            logger.debug(f"   GPU memory delta: {memory_delta:+.3f}GB")
            logger.debug(f"   Peak GPU memory: {end_stats.gpu_allocated_gb:.3f}GB")

    def optimize_batch_size(
        self, model_memory_gb: float, safety_margin: float = 0.1
    ) -> int:
        """
        Calculate optimal batch size based on available GPU memory.

        Args:
            model_memory_gb: Memory required per sample in GB
            safety_margin: Safety margin for memory calculations

        Returns:
            Optimal batch size
        """
        if self.device.type != "cuda":
            return 32  # Default for CPU

        stats = self.get_memory_stats()
        available_memory = stats.gpu_free_gb * (1.0 - safety_margin)

        if model_memory_gb <= 0:
            return 32

        optimal_batch = int(available_memory / model_memory_gb)

        # Reasonable bounds
        return max(1, min(optimal_batch, 128))

    def cleanup_memory(self, aggressive: bool = False):
        """Clean up GPU memory."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

            if aggressive:
                torch.cuda.synchronize()
                gc.collect()

        logger.debug("🧹 GPU memory cleaned up")

    def monitor_memory_usage(self, interval_seconds: float = 5.0):
        """Monitor memory usage in background thread."""

        def monitor():
            while True:
                stats = self.get_memory_stats()

                # Alert if memory usage is high
                if stats.gpu_allocated_gb > 6.0:  # RTX 4060 has 8GB
                    logger.warning(
                        f"⚠️ High GPU memory usage: {stats.gpu_allocated_gb:.2f}GB"
                    )

                if stats.system_memory_percent > 90.0:
                    logger.warning(
                        f"⚠️ High system memory usage: {stats.system_memory_percent:.1f}%"
                    )

                time.sleep(interval_seconds)

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        logger.info("📊 Memory monitoring started")


class DynamicBatchOptimizer:
    """
    Dynamic batch size optimization based on performance metrics.

    Features:
    - Real-time batch size adjustment
    - Performance monitoring and optimization
    - Memory-aware batching
    - Throughput maximization
    """

    def __init__(self, memory_manager: GPUMemoryManager, initial_batch_size: int = 16):
        self.memory_manager = memory_manager
        self.current_batch_size = initial_batch_size
        self.performance_history = []
        self.lock = threading.Lock()

    def optimize_batch_size(
        self,
        throughput: float,
        memory_usage_gb: float,
        target_memory_usage: float = 6.0,
    ) -> int:
        """
        Dynamically adjust batch size based on performance metrics.

        Args:
            throughput: Current throughput (items/second)
            memory_usage_gb: Current GPU memory usage
            target_memory_usage: Target memory usage threshold

        Returns:
            New optimal batch size
        """
        with self.lock:
            # Record performance
            self.performance_history.append(
                {
                    "batch_size": self.current_batch_size,
                    "throughput": throughput,
                    "memory_usage": memory_usage_gb,
                    "timestamp": time.time(),
                }
            )

            # Keep only recent history
            if len(self.performance_history) > 10:
                self.performance_history = self.performance_history[-10:]

            # Calculate optimal batch size
            if memory_usage_gb > target_memory_usage * 1.1:  # Over target
                new_batch_size = max(1, int(self.current_batch_size * 0.8))
                logger.info(
                    f"📉 Reducing batch size: {self.current_batch_size} → {new_batch_size} (memory)"
                )
            elif memory_usage_gb < target_memory_usage * 0.8:  # Under target
                new_batch_size = int(self.current_batch_size * 1.2)
                logger.info(
                    f"📈 Increasing batch size: {self.current_batch_size} → {new_batch_size} (memory)"
                )
            else:
                # Check if we can improve throughput
                recent_throughput = np.mean(
                    [p["throughput"] for p in self.performance_history[-3:]]
                )
                if throughput > recent_throughput * 1.1:
                    new_batch_size = int(self.current_batch_size * 1.1)
                    logger.info(
                        f"📈 Increasing batch size: {self.current_batch_size} → {new_batch_size} (throughput)"
                    )
                else:
                    new_batch_size = self.current_batch_size

            # Reasonable bounds
            self.current_batch_size = max(1, min(new_batch_size, 128))
            return self.current_batch_size


class PerformanceProfiler:
    """
    Performance profiling and optimization recommendations.

    Features:
    - Bottleneck identification
    - Performance recommendations
    - Resource utilization analysis
    - Optimization suggestions
    """

    def __init__(self, memory_manager: GPUMemoryManager):
        self.memory_manager = memory_manager
        self.profiling_data = []

    def start_profiling(self, operation_name: str):
        """Start profiling an operation."""
        self.current_profile = {
            "operation": operation_name,
            "start_time": time.time(),
            "start_memory": self.memory_manager.get_memory_stats(),
            "checkpoints": [],
        }

    def checkpoint(self, name: str):
        """Add a profiling checkpoint."""
        if hasattr(self, "current_profile"):
            checkpoint = {
                "name": name,
                "time": time.time(),
                "memory": self.memory_manager.get_memory_stats(),
            }
            self.current_profile["checkpoints"].append(checkpoint)

    def end_profiling(self) -> Dict[str, Any]:
        """End profiling and return analysis."""
        if not hasattr(self, "current_profile"):
            return {}

        profile = self.current_profile
        profile["end_time"] = time.time()
        profile["end_memory"] = self.memory_manager.get_memory_stats()

        # Calculate metrics
        total_time = profile["end_time"] - profile["start_time"]
        memory_delta = (
            profile["end_memory"].gpu_allocated_gb
            - profile["start_memory"].gpu_allocated_gb
        )

        analysis = {
            "operation": profile["operation"],
            "total_time": total_time,
            "memory_delta_gb": memory_delta,
            "avg_memory_gb": np.mean(
                [cp["memory"].gpu_allocated_gb for cp in profile["checkpoints"]]
            ),
            "bottlenecks": self._identify_bottlenecks(profile),
            "recommendations": self._generate_recommendations(profile),
        }

        self.profiling_data.append(analysis)
        return analysis

    def _identify_bottlenecks(self, profile: Dict) -> List[str]:
        """Identify performance bottlenecks."""
        bottlenecks = []

        # Check memory usage
        avg_memory = np.mean(
            [cp["memory"].gpu_allocated_gb for cp in profile["checkpoints"]]
        )
        if avg_memory > 6.0:  # High memory usage
            bottlenecks.append("High GPU memory usage - consider reducing batch size")

        # Check for memory spikes
        memory_values = [cp["memory"].gpu_allocated_gb for cp in profile["checkpoints"]]
        if len(memory_values) > 1:
            memory_variance = np.var(memory_values)
            if memory_variance > 0.5:  # High memory variance
                bottlenecks.append(
                    "Memory usage spikes detected - consider memory pooling"
                )

        return bottlenecks

    def _generate_recommendations(self, profile: Dict) -> List[str]:
        """Generate optimization recommendations."""
        recommendations = []

        total_time = profile["end_time"] - profile["start_time"]
        if total_time > 60:  # Long running operation
            recommendations.append(
                "Consider parallel processing for long-running operations"
            )

        memory_delta = (
            profile["end_memory"].gpu_allocated_gb
            - profile["start_memory"].gpu_allocated_gb
        )
        if memory_delta > 2.0:  # Significant memory increase
            recommendations.append(
                "High memory allocation - consider gradient checkpointing"
            )

        return recommendations


# Global instances for easy access
_gpu_config = GPUConfig(
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
_memory_manager = GPUMemoryManager(_gpu_config)
_batch_optimizer = DynamicBatchOptimizer(_memory_manager)
_profiler = PerformanceProfiler(_memory_manager)


def get_gpu_manager() -> GPUMemoryManager:
    """Get the global GPU memory manager."""
    return _memory_manager


def get_batch_optimizer() -> DynamicBatchOptimizer:
    """Get the global batch optimizer."""
    return _batch_optimizer


def get_profiler() -> PerformanceProfiler:
    """Get the global performance profiler."""
    return _profiler


def optimize_for_rtx4060():
    """Apply RTX 4060 specific optimizations."""
    if torch.cuda.is_available():
        # RTX 4060 specific settings
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Memory optimizations
        torch.cuda.set_per_process_memory_fraction(0.85)  # Use 85% of 8GB

        logger.info("🎮 RTX 4060 optimizations applied")
    else:
        logger.warning("⚠️ CUDA not available - RTX 4060 optimizations skipped")


# Initialize optimizations on import
optimize_for_rtx4060()
