"""
Example of a monitored learning loop with comprehensive feedback and alerting
"""

import random
import time
from typing import Dict, Any

from ..core import LearningLoop, HookRegistry, HookStage, Hook
from ..utils import PerformanceMonitor, SimpleConsoleAlertHandler
from .simple_model import SimpleClassificationModel


def monitored_learning_loop_example():
    """
    Comprehensive example with monitoring, alerting, and feedback collection
    """
    print("=== Monitored Learning Loop Example ===")
    
    # Initialize components
    model = SimpleClassificationModel(num_classes=3)
    hook_registry = HookRegistry()
    performance_monitor = PerformanceMonitor()
    
    # Set up alerting
    performance_monitor.alert_manager.add_handler(SimpleConsoleAlertHandler())
    
    # Add alert conditions
    performance_monitor.alert_manager.add_condition(
        'accuracy', 'less_than', 0.6, severity='warning'
    )
    performance_monitor.alert_manager.add_condition(
        'confidence', 'less_than', 0.5, severity='info'
    )
    performance_monitor.alert_manager.add_condition(
        'latency', 'greater_than', 1.0, severity='warning'
    )
    
    # Create loop with monitoring hooks
    loop = LearningLoop(model, hook_registry, max_iterations=40, retrain_threshold=8)
    
    # Add monitoring hooks
    def pre_inference_monitor(context: HookContext) -> Dict[str, Any]:
        """Monitor before inference"""
        performance_monitor.checkpoint("pre_inference")
        return context.data
    
    def post_inference_monitor(context: HookContext) -> Dict[str, Any]:
        """Monitor after inference and record metrics"""
        prediction = context.data
        
        # Calculate simulated latency
        latency = performance_monitor.get_time_since_checkpoint("pre_inference")
        
        # Record metrics
        performance_monitor.record_iteration_metric(
            iteration=context.iteration,
            metric_name="latency",
            value=latency,
            metadata={'stage': 'inference'}
        )
        
        performance_monitor.record_iteration_metric(
            iteration=context.iteration,
            metric_name="confidence",
            value=prediction.get('confidence', 0.8),
            metadata={'prediction': prediction}
        )
        
        return prediction
    
    def training_monitor(context: HookContext) -> Dict[str, Any]:
        """Monitor training metrics"""
        metrics = context.data
        
        if 'accuracy' in metrics:
            performance_monitor.record_iteration_metric(
                iteration=context.iteration,
                metric_name="accuracy",
                value=metrics['accuracy'],
                metadata={'training_cycle': metrics.get('training_iteration')}
            )
        
        return metrics
    
    def feedback_collector(context: HookContext) -> Dict[str, Any]:
        """Collect and analyze feedback"""
        feedback_data = context.data
        
        # Add feedback to performance monitor
        performance_monitor.record_iteration_feedback(
            iteration=context.iteration,
            feedback={
                'type': 'user_feedback',
                'quality': 'good' if random.random() > 0.3 else 'needs_improvement',
                'data': feedback_data
            }
        )
        
        return feedback_data
    
    # Register monitoring hooks
    hook_registry.register(Hook("pre_inference_monitor", pre_inference_monitor, HookStage.PRE_INFERENCE))
    hook_registry.register(Hook("post_inference_monitor", post_inference_monitor, HookStage.POST_INFERENCE))
    hook_registry.register(Hook("training_monitor", training_monitor, HookStage.POST_TRAINING))
    hook_registry.register(Hook("feedback_collector", feedback_collector, HookStage.FEEDBACK_COLLECTION))
    
    # Data generators
    def monitored_data_generator():
        performance_monitor.checkpoint("data_generation")
        return {
            'features': [random.random() * 10 for _ in range(5)],
            'timestamp': time.time()
        }
    
    def monitored_actual_generator():
        return random.randint(0, 2)
    
    # Run the monitored loop
    print("Starting monitored learning loop...")
    results = loop.run(monitored_data_generator, monitored_actual_generator)
    
    # Generate performance report
    print("\n=== Performance Report ===")
    report = performance_monitor.get_performance_report()
    
    print(f"Monitoring duration: {report['monitoring_duration']:.2f}s")
    print(f"Total metrics collected: {report['total_metrics']}")
    
    print("\nMetric Statistics:")
    for metric_name, stats in report['metric_statistics'].items():
        if stats:
            print(f"  {metric_name}:")
            print(f"    Count: {stats['count']}")
            print(f"    Mean: {stats['mean']:.4f}")
            print(f"    Min: {stats['min']:.4f}")
            print(f"    Max: {stats['max']:.4f}")
            print(f"    Latest: {stats['latest']:.4f}")
    
    print("\nRecent Alerts:")
    for alert in report['recent_alerts']:
        print(f"  {alert['metric']} {alert['condition']} {alert['threshold']} "
              f"(current: {alert['value']:.4f}) - {alert['severity']}")
    
    print("\nFeedback Statistics:")
    feedback_stats = report['feedback_statistics']
    print(f"  Total collected: {feedback_stats['total_collected']}")
    print(f"  By type: {feedback_stats['by_type']}")
    print(f"  By quality: {feedback_stats['by_quality']}")
    
    # Export report
    performance_monitor.export_report("performance_report.json")
    print("\nPerformance report exported to performance_report.json")
    
    # Loop metrics
    print("\n=== Loop Metrics ===")
    loop_metrics = loop.get_metrics()
    print(f"Total iterations: {loop_metrics['total_iterations']}")
    print(f"Successful iterations: {loop_metrics['successful_iterations']}")
    print(f"Failed iterations: {loop_metrics['failed_iterations']}")
    print(f"Success rate: {loop_metrics['success_rate']:.2%}")
    
    return loop, performance_monitor


if __name__ == "__main__":
    monitored_learning_loop_example()