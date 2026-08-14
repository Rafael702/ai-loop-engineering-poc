"""
Monitoring and feedback collection utilities for AI Loop Engineering
"""

import time
import json
import logging
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
import threading

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class Metric:
    """Represents a single metric measurement."""
    name: str
    value: float
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Alert:
    """Represents an alert triggered by monitoring conditions."""
    metric_name: str
    condition: str
    current_value: float
    threshold: float
    timestamp: float = field(default_factory=time.time)
    severity: str = "info"  # info, warning, error, critical


class MetricsCollector:
    """Collects and aggregates metrics from the learning loop."""
    
    def __init__(self, max_history: int = 1000):
        self.metrics: Dict[str, deque] = {}
        self.max_history = max_history
        self.lock = threading.Lock()
    
    def record(self, metric: Metric) -> None:
        """Record a metric measurement."""
        with self.lock:
            if metric.name not in self.metrics:
                self.metrics[metric.name] = deque(maxlen=self.max_history)
            self.metrics[metric.name].append(metric)
    
    def record_metric(self, name: str, value: float, metadata: Dict[str, Any] = None) -> None:
        """Convenience method to record a metric by name and value."""
        metric = Metric(name=name, value=value, metadata=metadata or {})
        self.record(metric)
    
    def get_metric_history(self, name: str) -> List[Metric]:
        """Get historical values for a specific metric."""
        with self.lock:
            return list(self.metrics.get(name, []))
    
    def get_latest_metric(self, name: str) -> Optional[Metric]:
        """Get the most recent value for a metric."""
        history = self.get_metric_history(name)
        return history[-1] if history else None
    
    def get_metric_statistics(self, name: str) -> Dict[str, float]:
        """Calculate statistics for a metric."""
        history = self.get_metric_history(name)
        if not history:
            return {}
        
        values = [m.value for m in history]
        return {
            'count': len(values),
            'mean': sum(values) / len(values),
            'min': min(values),
            'max': max(values),
            'latest': values[-1]
        }
    
    def get_all_metrics(self) -> Dict[str, List[Metric]]:
        """Get all collected metrics."""
        with self.lock:
            return {name: list(metrics) for name, metrics in self.metrics.items()}


class AlertManager:
    """Manages alerts based on metric thresholds."""
    
    def __init__(self):
        self.alerts: List[Alert] = []
        self.alert_conditions: Dict[str, Dict[str, Any]] = {}
        self.alert_handlers: List[Callable[[Alert], None]] = []
        self.lock = threading.Lock()
    
    def add_condition(self, 
                     metric_name: str, 
                     condition: str,  # 'greater_than', 'less_than', 'equals'
                     threshold: float,
                     severity: str = "warning") -> None:
        """Add an alert condition for a metric."""
        self.alert_conditions[metric_name] = {
            'condition': condition,
            'threshold': threshold,
            'severity': severity
        }
    
    def remove_condition(self, metric_name: str) -> None:
        """Remove alert condition for a metric."""
        if metric_name in self.alert_conditions:
            del self.alert_conditions[metric_name]
    
    def add_handler(self, handler: Callable[[Alert], None]) -> None:
        """Add a handler function for alerts."""
        self.alert_handlers.append(handler)
    
    def check_metric(self, metric: Metric) -> Optional[Alert]:
        """Check if a metric triggers any alert conditions."""
        if metric.name not in self.alert_conditions:
            return None
        
        condition = self.alert_conditions[metric.name]
        triggered = False
        
        if condition['condition'] == 'greater_than' and metric.value > condition['threshold']:
            triggered = True
        elif condition['condition'] == 'less_than' and metric.value < condition['threshold']:
            triggered = True
        elif condition['condition'] == 'equals' and metric.value == condition['threshold']:
            triggered = True
        
        if triggered:
            alert = Alert(
                metric_name=metric.name,
                condition=condition['condition'],
                current_value=metric.value,
                threshold=condition['threshold'],
                severity=condition['severity']
            )
            
            with self.lock:
                self.alerts.append(alert)
            
            # Call alert handlers
            for handler in self.alert_handlers:
                try:
                    handler(alert)
                except Exception as e:
                    logger.error(f"Alert handler failed: {e}")
            
            return alert
        
        return None
    
    def get_recent_alerts(self, limit: int = 10) -> List[Alert]:
        """Get recent alerts."""
        with self.lock:
            return self.alerts[-limit:]


class FeedbackCollector:
    """Collects and manages feedback from the learning loop."""
    
    def __init__(self, max_buffer_size: int = 10000):
        self.feedback_buffer: List[Dict[str, Any]] = []
        self.max_buffer_size = max_buffer_size
        self.feedback_stats: Dict[str, Any] = {
            'total_collected': 0,
            'by_type': {},
            'by_quality': {}
        }
        self.lock = threading.Lock()
    
    def collect(self, feedback: Dict[str, Any]) -> None:
        """Collect feedback data."""
        with self.lock:
            if len(self.feedback_buffer) >= self.max_buffer_size:
                self.feedback_buffer.pop(0)  # Remove oldest
            
            self.feedback_buffer.append(feedback)
            self.feedback_stats['total_collected'] += 1
            
            # Update statistics
            feedback_type = feedback.get('type', 'unknown')
            self.feedback_stats['by_type'][feedback_type] = \
                self.feedback_stats['by_type'].get(feedback_type, 0) + 1
            
            quality = feedback.get('quality', 'unrated')
            self.feedback_stats['by_quality'][quality] = \
                self.feedback_stats['by_quality'].get(quality, 0) + 1
    
    def get_feedback(self, limit: int = 100, 
                    filter_func: Optional[Callable[[Dict[str, Any]], bool]] = None) -> List[Dict[str, Any]]:
        """Get feedback with optional filtering."""
        with self.lock:
            if filter_func:
                filtered = [f for f in self.feedback_buffer if filter_func(f)]
                return filtered[-limit:]
            return self.feedback_buffer[-limit:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get feedback collection statistics."""
        with self.lock:
            return self.feedback_stats.copy()
    
    def clear_buffer(self) -> None:
        """Clear the feedback buffer."""
        with self.lock:
            self.feedback_buffer.clear()
    
    def export_feedback(self, filepath: str) -> None:
        """Export feedback to JSON file."""
        with self.lock:
            with open(filepath, 'w') as f:
                json.dump(self.feedback_buffer, f, indent=2, default=str)


class PerformanceMonitor:
    """Comprehensive performance monitoring for the learning loop."""
    
    def __init__(self):
        self.metrics_collector = MetricsCollector()
        self.alert_manager = AlertManager()
        self.feedback_collector = FeedbackCollector()
        self.start_time = time.time()
        self.checkpoints: Dict[str, float] = {}
    
    def record_iteration_metric(self, 
                                iteration: int, 
                                metric_name: str, 
                                value: float, 
                                metadata: Dict[str, Any] = None) -> None:
        """Record a metric for a specific iteration."""
        metadata = metadata or {}
        metadata['iteration'] = iteration
        self.metrics_collector.record_metric(metric_name, value, metadata)
        
        # Check for alerts
        metric = Metric(name=metric_name, value=value, metadata=metadata)
        self.alert_manager.check_metric(metric)
    
    def record_iteration_feedback(self, iteration: int, feedback: Dict[str, Any]) -> None:
        """Record feedback for a specific iteration."""
        feedback['iteration'] = iteration
        feedback['timestamp'] = time.time()
        self.feedback_collector.collect(feedback)
    
    def checkpoint(self, name: str) -> None:
        """Create a performance checkpoint."""
        self.checkpoints[name] = time.time()
    
    def get_time_since_checkpoint(self, name: str) -> float:
        """Get time elapsed since a checkpoint."""
        if name in self.checkpoints:
            return time.time() - self.checkpoints[name]
        return 0.0
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Generate a comprehensive performance report."""
        return {
            'monitoring_duration': time.time() - self.start_time,
            'total_metrics': len(self.metrics_collector.get_all_metrics()),
            'metric_statistics': {
                name: self.metrics_collector.get_metric_statistics(name)
                for name in self.metrics_collector.metrics.keys()
            },
            'recent_alerts': [
                {
                    'metric': alert.metric_name,
                    'condition': alert.condition,
                    'value': alert.current_value,
                    'threshold': alert.threshold,
                    'severity': alert.severity,
                    'timestamp': alert.timestamp
                }
                for alert in self.alert_manager.get_recent_alerts()
            ],
            'feedback_statistics': self.feedback_collector.get_statistics(),
            'checkpoints': self.checkpoints
        }
    
    def export_report(self, filepath: str) -> None:
        """Export performance report to file."""
        report = self.get_performance_report()
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2, default=str)


class SimpleConsoleAlertHandler:
    """Simple alert handler that prints to console."""
    
    def __call__(self, alert: Alert) -> None:
        timestamp = datetime.fromtimestamp(alert.timestamp).strftime('%Y-%m-%d %H:%M:%S')
        print(f"[{timestamp}] ALERT: {alert.metric_name} {alert.condition} {alert.threshold} "
              f"(current: {alert.current_value}) - Severity: {alert.severity}")


class LoggingAlertHandler:
    """Alert handler that logs to logging system."""
    
    def __init__(self, logger_name: str = "ai_loop_alerts"):
        self.logger = logging.getLogger(logger_name)
    
    def __call__(self, alert: Alert) -> None:
        log_method = {
            'info': self.logger.info,
            'warning': self.logger.warning,
            'error': self.logger.error,
            'critical': self.logger.critical
        }.get(alert.severity, self.logger.info)
        
        log_method(f"Alert triggered: {alert.metric_name} {alert.condition} {alert.threshold} "
                  f"(current: {alert.current_value})")