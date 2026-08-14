"""
Examples module for AI Loop Engineering
"""

from .simple_model import SimpleClassificationModel, RegressionModel, TextClassificationModel
from .learning_loops import (
    active_learning_loop_example,
    feedback_loop_example,
    continuous_learning_loop_example,
    adaptive_learning_loop_example,
    multi_objective_loop_example
)
from .monitored_loop import monitored_learning_loop_example

__all__ = [
    'SimpleClassificationModel',
    'RegressionModel',
    'TextClassificationModel',
    'active_learning_loop_example',
    'feedback_loop_example',
    'continuous_learning_loop_example',
    'adaptive_learning_loop_example',
    'multi_objective_loop_example',
    'monitored_learning_loop_example'
]