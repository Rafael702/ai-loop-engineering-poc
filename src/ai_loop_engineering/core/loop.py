"""
Core Loop Engineering System for AI
Implements the main learning loop with hook integration.
"""

from typing import Any, Dict, List, Optional, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import time
import json
from datetime import datetime

from .hooks import HookRegistry, HookStage, HookContext


@dataclass
class LoopIteration:
    """Represents a single iteration in the learning loop."""
    iteration_number: int
    input_data: Any
    prediction: Any
    actual: Optional[Any] = None
    feedback: Optional[Any] = None
    metrics: Dict[str, float] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    success: bool = True
    error_message: Optional[str] = None


@dataclass
class LoopState:
    """Maintains the state of the learning loop across iterations."""
    current_iteration: int = 0
    total_iterations: int = 0
    metrics_history: List[Dict[str, float]] = field(default_factory=list)
    feedback_buffer: List[Dict[str, Any]] = field(default_factory=list)
    is_running: bool = False
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert state to dictionary for serialization."""
        return {
            'current_iteration': self.current_iteration,
            'total_iterations': self.total_iterations,
            'metrics_history': self.metrics_history,
            'feedback_buffer_size': len(self.feedback_buffer),
            'is_running': self.is_running,
            'start_time': self.start_time,
            'end_time': self.end_time,
            'duration': self.end_time - self.start_time if self.end_time and self.start_time else None
        }


class BaseAIModel(ABC):
    """Abstract base class for AI models in the loop."""
    
    @abstractmethod
    def predict(self, input_data: Any) -> Any:
        """Make a prediction on input data."""
        pass
    
    @abstractmethod
    def train(self, training_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Train the model with data and return training metrics."""
        pass
    
    @abstractmethod
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Evaluate the model and return metrics."""
        pass


class LearningLoop:
    """
    Main learning loop engine with hook support.
    Implements the complete AI learning cycle: inference → feedback → training.
    """
    
    def __init__(self, 
                 model: BaseAIModel,
                 hook_registry: Optional[HookRegistry] = None,
                 max_iterations: int = 1000,
                 retrain_threshold: int = 100):
        self.model = model
        self.hook_registry = hook_registry or HookRegistry()
        self.max_iterations = max_iterations
        self.retrain_threshold = retrain_threshold
        self.state = LoopState()
        self.iteration_history: List[LoopIteration] = []
    
    def _execute_hooks(self, stage: HookStage, data: Any) -> Any:
        """Execute all hooks for a given stage."""
        hooks = self.hook_registry.get_hooks(stage)
        context = HookContext(
            stage=stage,
            data=data,
            metadata={
                'iteration': self.state.current_iteration,
                'timestamp': time.time()
            },
            timestamp=time.time(),
            iteration=self.state.current_iteration
        )
        
        result = data
        for hook in hooks:
            context.data = result
            result = hook.execute(context)
        
        return result
    
    def inference(self, input_data: Any) -> LoopIteration:
        """Perform inference with hook support."""
        iteration = LoopIteration(
            iteration_number=self.state.current_iteration,
            input_data=input_data
        )
        
        try:
            # Pre-inference hooks
            processed_input = self._execute_hooks(HookStage.PRE_INFERENCE, input_data)
            
            # Model prediction
            prediction = self.model.predict(processed_input)
            iteration.prediction = prediction
            
            # Post-inference hooks
            processed_prediction = self._execute_hooks(HookStage.POST_INFERENCE, prediction)
            iteration.prediction = processed_prediction
            
            iteration.success = True
            
        except Exception as e:
            iteration.success = False
            iteration.error_message = str(e)
            # Error handling hooks
            self._execute_hooks(HookStage.ERROR_HANDLING, {
                'error': e,
                'iteration': iteration
            })
        
        return iteration
    
    def collect_feedback(self, 
                        iteration: LoopIteration, 
                        actual: Any, 
                        feedback: Any = None) -> None:
        """Collect feedback for an iteration."""
        iteration.actual = actual
        iteration.feedback = feedback
        
        feedback_data = {
            'iteration': iteration.iteration_number,
            'input': iteration.input_data,
            'prediction': iteration.prediction,
            'actual': actual,
            'feedback': feedback,
            'timestamp': time.time()
        }
        
        # Feedback collection hooks
        processed_feedback = self._execute_hooks(HookStage.FEEDBACK_COLLECTION, feedback_data)
        self.state.feedback_buffer.append(processed_feedback)
    
    def should_retrain(self) -> bool:
        """Determine if model should be retrained based on feedback buffer."""
        return len(self.state.feedback_buffer) >= self.retrain_threshold
    
    def retrain(self) -> Dict[str, float]:
        """Retrain the model with collected feedback."""
        if not self.should_retrain():
            return {'status': 'skipped', 'reason': 'Insufficient feedback'}
        
        try:
            # Pre-training hooks
            training_data = self._execute_hooks(HookStage.PRE_TRAINING, self.state.feedback_buffer)
            
            # Train model
            training_metrics = self.model.train(training_data)
            
            # Post-training hooks
            processed_metrics = self._execute_hooks(HookStage.POST_TRAINING, training_metrics)
            
            # Clear feedback buffer after successful training
            self.state.feedback_buffer.clear()
            
            return processed_metrics
            
        except Exception as e:
            self._execute_hooks(HookStage.ERROR_HANDLING, {
                'error': e,
                'stage': 'training'
            })
            raise
    
    def single_iteration(self, input_data: Any, actual: Any = None, feedback: Any = None) -> LoopIteration:
        """Execute a single complete iteration of the learning loop."""
        self.state.current_iteration += 1
        
        # Inference
        iteration = self.inference(input_data)
        
        # Collect feedback if provided
        if actual is not None:
            self.collect_feedback(iteration, actual, feedback)
        
        # Store iteration
        self.iteration_history.append(iteration)
        
        # Check if retraining is needed
        if self.should_retrain():
            print(f"Retraining threshold reached at iteration {self.state.current_iteration}")
            training_metrics = self.retrain()
            iteration.metrics.update(training_metrics)
        
        return iteration
    
    def run(self, data_generator: Callable[[], Any], 
            actual_generator: Optional[Callable[[], Any]] = None,
            feedback_generator: Optional[Callable[[], Any]] = None) -> List[LoopIteration]:
        """Run the complete learning loop until max iterations or stop condition."""
        self.state.is_running = True
        self.state.start_time = time.time()
        self.state.total_iterations = self.max_iterations
        
        results = []
        
        try:
            while self.state.current_iteration < self.max_iterations and self.state.is_running:
                input_data = data_generator()
                actual = actual_generator() if actual_generator else None
                feedback = feedback_generator() if feedback_generator else None
                
                iteration = self.single_iteration(input_data, actual, feedback)
                results.append(iteration)
                
                # Optional: add stop condition logic here
                
        finally:
            self.state.is_running = False
            self.state.end_time = time.time()
        
        return results
    
    def stop(self) -> None:
        """Stop the learning loop."""
        self.state.is_running = False
    
    def get_state(self) -> LoopState:
        """Get current loop state."""
        return self.state
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get comprehensive metrics about the loop execution."""
        successful_iterations = [i for i in self.iteration_history if i.success]
        failed_iterations = [i for i in self.iteration_history if not i.success]
        
        return {
            'state': self.state.to_dict(),
            'total_iterations': len(self.iteration_history),
            'successful_iterations': len(successful_iterations),
            'failed_iterations': len(failed_iterations),
            'success_rate': len(successful_iterations) / len(self.iteration_history) if self.iteration_history else 0,
            'hook_metrics': self.hook_registry.get_metrics()
        }
    
    def save_state(self, filepath: str) -> None:
        """Save current state to file."""
        with open(filepath, 'w') as f:
            json.dump(self.get_metrics(), f, indent=2)
    
    def load_state(self, filepath: str) -> None:
        """Load state from file (basic implementation)."""
        with open(filepath, 'r') as f:
            data = json.load(f)
            # Restore basic state (full restoration would need more logic)
            self.state.current_iteration = data['state']['current_iteration']