"""
Core Hook System for AI Loop Engineering
Provides a flexible hook mechanism for intercepting and modifying AI pipeline stages.
"""

from typing import Callable, Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HookStage(Enum):
    """Enumeration of available hook stages in the AI pipeline."""
    PRE_INFERENCE = "pre_inference"
    POST_INFERENCE = "post_inference"
    PRE_TRAINING = "pre_training"
    POST_TRAINING = "post_training"
    FEEDBACK_COLLECTION = "feedback_collection"
    ERROR_HANDLING = "error_handling"


@dataclass
class HookContext:
    """Context object passed to hooks containing pipeline state."""
    stage: HookStage
    data: Any
    metadata: Dict[str, Any]
    timestamp: float
    iteration: int


class Hook:
    """Represents a single hook with execution logic."""
    
    def __init__(self, 
                 name: str, 
                 func: Callable, 
                 stage: HookStage,
                 priority: int = 0,
                 enabled: bool = True):
        self.name = name
        self.func = func
        self.stage = stage
        self.priority = priority
        self.enabled = enabled
        self.execution_count = 0
        self.execution_time = 0.0
        self.errors = 0
    
    def execute(self, context: HookContext) -> Any:
        """Execute the hook with error handling and metrics."""
        if not self.enabled:
            return context.data
        
        start_time = time.time()
        try:
            logger.info(f"Executing hook: {self.name} at stage: {self.stage.value}")
            result = self.func(context)
            self.execution_count += 1
            self.execution_time += time.time() - start_time
            return result
        except Exception as e:
            self.errors += 1
            logger.error(f"Hook {self.name} failed: {str(e)}")
            raise
    
    def __lt__(self, other):
        """Enable sorting by priority."""
        return self.priority < other.priority


class HookRegistry:
    """Central registry for managing hooks across different stages."""
    
    def __init__(self):
        self.hooks: Dict[HookStage, List[Hook]] = {
            stage: [] for stage in HookStage
        }
        self.global_hooks: List[Hook] = []
    
    def register(self, 
                hook: Hook, 
                global_hook: bool = False) -> None:
        """Register a hook to a specific stage or globally."""
        if global_hook:
            self.global_hooks.append(hook)
        else:
            self.hooks[hook.stage].append(hook)
            # Sort by priority
            self.hooks[hook.stage].sort()
    
    def unregister(self, hook_name: str, stage: Optional[HookStage] = None) -> bool:
        """Remove a hook by name from specific stage or all stages."""
        if stage:
            self.hooks[stage] = [h for h in self.hooks[stage] if h.name != hook_name]
        else:
            for stage_hooks in self.hooks.values():
                stage_hooks[:] = [h for h in stage_hooks if h.name != hook_name]
            self.global_hooks[:] = [h for h in self.global_hooks if h.name != hook_name]
        return True
    
    def get_hooks(self, stage: HookStage) -> List[Hook]:
        """Get all hooks for a specific stage, including global hooks."""
        stage_hooks = self.hooks[stage].copy()
        global_hooks_for_stage = [h for h in self.global_hooks if h.stage == stage or h.stage is None]
        return sorted(stage_hooks + global_hooks_for_stage)
    
    def enable_hook(self, hook_name: str) -> bool:
        """Enable a hook by name."""
        for stage_hooks in self.hooks.values():
            for hook in stage_hooks:
                if hook.name == hook_name:
                    hook.enabled = True
                    return True
        for hook in self.global_hooks:
            if hook.name == hook_name:
                hook.enabled = True
                return True
        return False
    
    def disable_hook(self, hook_name: str) -> bool:
        """Disable a hook by name."""
        for stage_hooks in self.hooks.values():
            for hook in stage_hooks:
                if hook.name == hook_name:
                    hook.enabled = False
                    return True
        for hook in self.global_hooks:
            if hook.name == hook_name:
                hook.enabled = False
                return True
        return False
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get execution metrics for all hooks."""
        metrics = {}
        for stage, hooks in self.hooks.items():
            for hook in hooks:
                metrics[hook.name] = {
                    'stage': stage.value,
                    'execution_count': hook.execution_count,
                    'total_execution_time': hook.execution_time,
                    'average_execution_time': hook.execution_time / hook.execution_count if hook.execution_count > 0 else 0,
                    'errors': hook.errors,
                    'enabled': hook.enabled
                }
        for hook in self.global_hooks:
            metrics[hook.name] = {
                'stage': 'global',
                'execution_count': hook.execution_count,
                'total_execution_time': hook.execution_time,
                'average_execution_time': hook.execution_time / hook.execution_count if hook.execution_count > 0 else 0,
                'errors': hook.errors,
                'enabled': hook.enabled
            }
        return metrics


def hook_decorator(stage: HookStage, priority: int = 0):
    """Decorator for easily creating hooks from functions."""
    def decorator(func):
        def wrapper(registry: HookRegistry):
            hook = Hook(
                name=func.__name__,
                func=func,
                stage=stage,
                priority=priority
            )
            registry.register(hook)
            return func
        return wrapper
    return decorator