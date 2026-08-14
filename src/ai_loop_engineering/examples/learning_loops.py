"""
Example implementations of different learning loops with AI
"""

import random
import time
from typing import List, Dict, Any, Callable

from ..core import LearningLoop, HookRegistry, HookStage, HookContext, Hook
from .simple_model import SimpleClassificationModel, RegressionModel, TextClassificationModel


def active_learning_loop_example():
    """
    Active Learning Loop: Model identifies uncertain samples and requests labels
    """
    print("=== Active Learning Loop Example ===")
    
    # Initialize model and loop
    model = SimpleClassificationModel(num_classes=3)
    hook_registry = HookRegistry()
    loop = LearningLoop(model, hook_registry, max_iterations=50, retrain_threshold=10)
    
    # Add hooks for uncertainty sampling
    def uncertainty_sampler(context: HookContext) -> Dict[str, Any]:
        """Hook to identify uncertain predictions for active learning"""
        prediction = context.data
        if prediction.get('confidence', 1.0) < 0.7:
            return {
                **prediction,
                'needs_label': True,
                'uncertainty_score': 1.0 - prediction.get('confidence', 1.0)
            }
        return prediction
    
    hook_registry.register(
        Hook(name="uncertainty_sampler", func=uncertainty_sampler, stage=HookStage.POST_INFERENCE)
    )
    
    # Simulate data stream
    def data_generator():
        return {
            'features': [random.random() * 10 for _ in range(5)],
            'sample_id': random.randint(1000, 9999)
        }
    
    def actual_generator():
        return random.randint(0, 2)  # Ground truth labels
    
    # Run the loop
    results = loop.run(data_generator, actual_generator)
    
    print(f"Completed {len(results)} iterations")
    print(f"Model accuracy: {model.accuracy_history[-1] if model.accuracy_history else 'N/A'}")
    print(f"Total training cycles: {model.training_count}")
    
    return loop


def feedback_loop_example():
    """
    Feedback Loop: Continuous learning from user feedback
    """
    print("\n=== Feedback Loop Example ===")
    
    model = TextClassificationModel(['positive', 'negative', 'neutral'])
    hook_registry = HookRegistry()
    loop = LearningLoop(model, hook_registry, max_iterations=30, retrain_threshold=5)
    
    # Add logging hook
    def feedback_logger(context: HookContext) -> Dict[str, Any]:
        """Log all feedback for analysis"""
        feedback_data = context.data
        print(f"Feedback received: {feedback_data.get('feedback', 'no feedback')}")
        return feedback_data
    
    hook_registry.register(
        Hook(name="feedback_logger", func=feedback_logger, stage=HookStage.FEEDBACK_COLLECTION)
    )
    
    # Simulate text data stream
    sample_texts = [
        "I love this product!", "This is terrible", "It's okay",
        "Amazing experience", "Not good at all", "Average quality",
        "Best purchase ever", "Very disappointed", "Just fine"
    ]
    
    def text_generator():
        return {
            'text': random.choice(sample_texts),
            'timestamp': time.time()
        }
    
    def sentiment_generator():
        return random.choice(['positive', 'negative', 'neutral'])
    
    # Run the loop
    results = loop.run(text_generator, sentiment_generator)
    
    print(f"Processed {len(results)} text samples")
    print(f"Vocabulary size: {len(model.word_weights)}")
    print(f"Training cycles: {model.training_count}")
    
    return loop


def continuous_learning_loop_example():
    """
    Continuous Learning Loop: Model improves over time without catastrophic forgetting
    """
    print("\n=== Continuous Learning Loop Example ===")
    
    model = RegressionModel()
    hook_registry = HookRegistry()
    loop = LearningLoop(model, hook_registry, max_iterations=100, retrain_threshold=20)
    
    # Add performance monitoring hook
    def performance_monitor(context: HookContext) -> Dict[str, Any]:
        """Monitor model performance over time"""
        metrics = context.data
        if 'mse' in metrics:
            print(f"Training MSE: {metrics['mse']:.4f}")
        return metrics
    
    hook_registry.register(
        Hook(name="performance_monitor", func=performance_monitor, stage=HookStage.POST_TRAINING)
    )
    
    # Simulate regression data
    def regression_data_generator():
        x = random.uniform(-10, 10)
        # True relationship: y = 2x + 1 + noise
        y = 2 * x + 1 + random.gauss(0, 0.5)
        return {'x': x}
    
    def regression_actual_generator():
        x = random.uniform(-10, 10)
        return 2 * x + 1 + random.gauss(0, 0.5)
    
    # Run the loop
    results = loop.run(regression_data_generator, regression_actual_generator)
    
    print(f"Final coefficients: {model.coefficients}")
    print(f"True coefficients: [2.0, 1.0]")
    print(f"Final MSE: {model.mse_history[-1] if model.mse_history else 'N/A'}")
    
    return loop


def adaptive_learning_loop_example():
    """
    Adaptive Learning Loop: Model adapts to changing data distributions
    """
    print("\n=== Adaptive Learning Loop Example ===")
    
    model = SimpleClassificationModel(num_classes=2)
    hook_registry = HookRegistry()
    loop = LearningLoop(model, hook_registry, max_iterations=80, retrain_threshold=15)
    
    # Add concept drift detection hook
    drift_detected = False
    
    def drift_detector(context: HookContext) -> Dict[str, Any]:
        """Detect when data distribution changes"""
        nonlocal drift_detected
        prediction = context.data
        
        # Simulate drift detection
        if context.iteration > 40 and not drift_detected:
            print("Concept drift detected at iteration {}".format(context.iteration))
            drift_detected = True
        
        return prediction
    
    hook_registry.register(
        Hook(name="drift_detector", func=drift_detector, stage=HookStage.POST_INFERENCE)
    )
    
    # Simulate changing data distribution
    def adaptive_data_generator():
        # After iteration 40, change the data distribution
        if loop.state.current_iteration > 40:
            # New distribution
            return {
                'features': [random.random() * 20 + 5 for _ in range(3)],
                'distribution': 'shifted'
            }
        else:
            # Original distribution
            return {
                'features': [random.random() * 10 for _ in range(3)],
                'distribution': 'original'
            }
    
    def adaptive_actual_generator():
        if loop.state.current_iteration > 40:
            return random.randint(0, 1)  # Different label distribution
        else:
            return random.randint(0, 1)
    
    # Run the loop
    results = loop.run(adaptive_data_generator, adaptive_actual_generator)
    
    print(f"Adapted to {model.training_count} training cycles")
    print(f"Final accuracy: {model.accuracy_history[-1] if model.accuracy_history else 'N/A'}")
    
    return loop


def multi_objective_loop_example():
    """
    Multi-Objective Learning Loop: Balance multiple objectives
    """
    print("\n=== Multi-Objective Learning Loop Example ===")
    
    model = SimpleClassificationModel(num_classes=4)
    hook_registry = HookRegistry()
    loop = LearningLoop(model, hook_registry, max_iterations=60, retrain_threshold=12)
    
    # Track multiple objectives
    objectives = {
        'accuracy': [],
        'latency': [],
        'confidence': []
    }
    
    def multi_objective_tracker(context: HookContext) -> Dict[str, Any]:
        """Track multiple performance objectives"""
        prediction = context.data
        
        # Simulate latency measurement
        latency = random.uniform(0.1, 2.0)
        
        objectives['accuracy'].append(random.uniform(0.7, 0.95))
        objectives['latency'].append(latency)
        objectives['confidence'].append(prediction.get('confidence', 0.8))
        
        # Add objective scores to prediction
        prediction['objectives'] = {
            'accuracy_score': objectives['accuracy'][-1],
            'latency_score': 1.0 / latency,  # Lower latency is better
            'confidence_score': prediction.get('confidence', 0.8)
        }
        
        return prediction
    
    hook_registry.register(
        Hook(name="multi_objective_tracker", func=multi_objective_tracker, stage=HookStage.POST_INFERENCE)
    )
    
    def multi_objective_data_generator():
        return {
            'features': [random.random() * 15 for _ in range(4)],
            'priority': random.choice(['low', 'medium', 'high'])
        }
    
    def multi_objective_actual_generator():
        return random.randint(0, 3)
    
    # Run the loop
    results = loop.run(multi_objective_data_generator, multi_objective_actual_generator)
    
    # Calculate average objective scores
    avg_accuracy = sum(objectives['accuracy']) / len(objectives['accuracy'])
    avg_latency = sum(objectives['latency']) / len(objectives['latency'])
    avg_confidence = sum(objectives['confidence']) / len(objectives['confidence'])
    
    print(f"Average accuracy: {avg_accuracy:.3f}")
    print(f"Average latency: {avg_latency:.3f}s")
    print(f"Average confidence: {avg_confidence:.3f}")
    
    return loop


if __name__ == "__main__":
    # Run all examples
    active_learning_loop_example()
    feedback_loop_example()
    continuous_learning_loop_example()
    adaptive_learning_loop_example()
    multi_objective_loop_example()
    
    print("\n=== All examples completed successfully! ===")