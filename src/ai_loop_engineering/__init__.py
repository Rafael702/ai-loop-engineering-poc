"""
AI Loop Engineering - A framework for implementing learning loops with hooks and monitoring
"""

__version__ = "0.1.0"
__author__ = "AI Loop Engineering Team"
__description__ = "A framework for implementing learning loops with hooks and monitoring"

from .core import (
    Hook,
    HookRegistry,
    HookStage,
    HookContext,
    hook_decorator,
    LearningLoop,
    BaseAIModel,
    LoopIteration,
    LoopState
)

from .utils import (
    MetricsCollector,
    AlertManager,
    FeedbackCollector,
    PerformanceMonitor,
    SimpleConsoleAlertHandler,
    LoggingAlertHandler,
    Metric,
    Alert
)

from .examples import (
    SimpleClassificationModel,
    RegressionModel,
    TextClassificationModel,
    active_learning_loop_example,
    feedback_loop_example,
    continuous_learning_loop_example,
    adaptive_learning_loop_example,
    multi_objective_loop_example,
    monitored_learning_loop_example
)

__all__ = [
    # Core components
    'Hook',
    'HookRegistry',
    'HookStage',
    'HookContext',
    'hook_decorator',
    'LearningLoop',
    'BaseAIModel',
    'LoopIteration',
    'LoopState',
    
    # Utilities
    'MetricsCollector',
    'AlertManager',
    'FeedbackCollector',
    'PerformanceMonitor',
    'SimpleConsoleAlertHandler',
    'LoggingAlertHandler',
    'Metric',
    'Alert',
    
    # Example models
    'SimpleClassificationModel',
    'RegressionModel',
    'TextClassificationModel',
    
    # Example loops
    'active_learning_loop_example',
    'feedback_loop_example',
    'continuous_learning_loop_example',
    'adaptive_learning_loop_example',
    'multi_objective_loop_example',
    'monitored_learning_loop_example'
]