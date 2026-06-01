"""
Benchmarks Package

Contains benchmark datasets and evaluation utilities for testing
context representation strategies on document QA tasks.
"""

from Experiments.benchmarks.base_benchmark import BaseBenchmark, BenchmarkResult
from Experiments.benchmarks.docfinqa import DocFinQABenchmark

__all__ = ['BaseBenchmark', 'BenchmarkResult', 'DocFinQABenchmark']
