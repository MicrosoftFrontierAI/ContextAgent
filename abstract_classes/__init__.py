"""
Abstract Classes Package

Reusable abstract base classes and utilities for LLM-based document processing experiments.

This package provides:
- AbstractStrategy: Base class for context representation strategies
- AbstractExperiment: Base class for running experiments/benchmarks
- AbstractEvaluation: Base class for evaluation methods
- AbstractLLMClient: Base class for LLM interactions with retry logic
- AbstractToolExecutor: Base class for tool calling infrastructure
- Trajectory: Classes for tracking conversation history
- Utility modules for common operations

Usage:
    from abstract_classes import AbstractStrategy, AbstractExperiment, AbstractLLMClient
    from abstract_classes import Trajectory, TrajectoryTurn
"""

from abstract_classes.strategy import AbstractStrategy, StrategyConfig, StrategyResult
from abstract_classes.experiment import AbstractExperiment, ExperimentConfig, ExperimentResult, ExperimentSummary
from abstract_classes.evaluation import AbstractEvaluation, EvaluationResult
from abstract_classes.llm_client import (
    AbstractLLMClient, 
    LLMConfig, 
    LLMRetryConfig, 
    LLMResponse,
    Trajectory,
    TrajectoryTurn,
    MockLLMClient
)
from abstract_classes.tool_executor import (
    AbstractToolExecutor, 
    ToolDefinition, 
    ToolParameter,
    ToolParameterType,
    ToolResult,
    SimpleToolExecutor,
    tool,
    collect_tools
)

__all__ = [
    # Strategy
    'AbstractStrategy',
    'StrategyConfig', 
    'StrategyResult',
    # Experiment
    'AbstractExperiment',
    'ExperimentConfig',
    'ExperimentResult',
    'ExperimentSummary',
    # Evaluation
    'AbstractEvaluation',
    'EvaluationResult',
    # LLM
    'AbstractLLMClient',
    'LLMConfig',
    'LLMRetryConfig',
    'LLMResponse',
    'Trajectory',
    'TrajectoryTurn',
    'MockLLMClient',
    # Tools
    'AbstractToolExecutor',
    'ToolDefinition',
    'ToolParameter',
    'ToolParameterType',
    'ToolResult',
    'SimpleToolExecutor',
    'tool',
    'collect_tools',
]
