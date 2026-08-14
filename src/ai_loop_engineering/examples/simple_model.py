"""
Simple AI Model implementations for demonstration
"""

import random
import time
from typing import Any, Dict, List
from collections import defaultdict

from ..core import BaseAIModel


class SimpleClassificationModel(BaseAIModel):
    """A simple classification model for demonstration purposes."""
    
    def __init__(self, num_classes: int = 3):
        self.num_classes = num_classes
        self.weights = defaultdict(float)
        self.training_count = 0
        self.accuracy_history = []
    
    def predict(self, input_data: Any) -> Any:
        """Make a prediction based on simple rules."""
        if isinstance(input_data, dict):
            features = input_data.get('features', [])
        elif isinstance(input_data, (list, tuple)):
            features = list(input_data)
        else:
            features = [input_data]
        
        # Simple prediction logic based on feature sum
        if not features:
            return random.randint(0, self.num_classes - 1)
        
        feature_sum = sum(features) if all(isinstance(f, (int, float)) for f in features) else len(features)
        prediction = int(feature_sum % self.num_classes)
        
        return {
            'class': prediction,
            'confidence': random.uniform(0.5, 0.95),
            'features_used': len(features)
        }
    
    def train(self, training_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Train the model with collected data."""
        self.training_count += 1
        
        # Simulate training by updating weights
        for data_point in training_data:
            if 'input' in data_point and 'actual' in data_point:
                input_data = data_point['input']
                actual = data_point['actual']
                
                # Simple weight update simulation
                if isinstance(input_data, dict):
                    features = input_data.get('features', [])
                else:
                    features = [input_data]
                
                for i, feature in enumerate(features):
                    key = f"feature_{i}"
                    self.weights[key] += 0.1 * (actual - self.predict(input_data)['class'])
        
        # Calculate simulated accuracy
        accuracy = self._calculate_accuracy(training_data)
        self.accuracy_history.append(accuracy)
        
        return {
            'training_iteration': self.training_count,
            'accuracy': accuracy,
            'samples_processed': len(training_data),
            'weight_updates': len(self.weights)
        }
    
    def _calculate_accuracy(self, test_data: List[Dict[str, Any]]) -> float:
        """Calculate accuracy on test data."""
        if not test_data:
            return 0.0
        
        correct = 0
        for data_point in test_data:
            if 'input' in data_point and 'actual' in data_point:
                prediction = self.predict(data_point['input'])
                if prediction['class'] == data_point['actual']:
                    correct += 1
        
        return correct / len(test_data)
    
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Evaluate the model and return metrics."""
        accuracy = self._calculate_accuracy(test_data)
        
        return {
            'accuracy': accuracy,
            'total_predictions': len(test_data),
            'model_complexity': len(self.weights),
            'training_iterations': self.training_count
        }


class RegressionModel(BaseAIModel):
    """A simple regression model for demonstration."""
    
    def __init__(self):
        self.coefficients = [0.0, 0.0]  # Simple linear regression: y = ax + b
        self.training_count = 0
        self.mse_history = []
    
    def predict(self, input_data: Any) -> Any:
        """Make a regression prediction."""
        if isinstance(input_data, dict):
            x = input_data.get('x', 0)
        elif isinstance(input_data, (int, float)):
            x = input_data
        else:
            x = 0
        
        prediction = self.coefficients[0] * x + self.coefficients[1]
        
        return {
            'prediction': prediction,
            'x': x,
            'model_type': 'linear_regression'
        }
    
    def train(self, training_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Train the regression model."""
        self.training_count += 1
        
        # Simple gradient descent simulation
        learning_rate = 0.01
        
        for data_point in training_data:
            if 'input' in data_point and 'actual' in data_point:
                x = data_point['input'].get('x', 0) if isinstance(data_point['input'], dict) else data_point['input']
                y_actual = data_point['actual']
                
                y_pred = self.predict(x)['prediction']
                error = y_pred - y_actual
                
                # Update coefficients
                self.coefficients[0] -= learning_rate * error * x
                self.coefficients[1] -= learning_rate * error
        
        # Calculate MSE
        mse = self._calculate_mse(training_data)
        self.mse_history.append(mse)
        
        return {
            'training_iteration': self.training_count,
            'mse': mse,
            'coefficients': self.coefficients.copy(),
            'samples_processed': len(training_data)
        }
    
    def _calculate_mse(self, test_data: List[Dict[str, Any]]) -> float:
        """Calculate mean squared error."""
        if not test_data:
            return 0.0
        
        squared_errors = []
        for data_point in test_data:
            if 'input' in data_point and 'actual' in data_point:
                prediction = self.predict(data_point['input'])['prediction']
                error = prediction - data_point['actual']
                squared_errors.append(error ** 2)
        
        return sum(squared_errors) / len(squared_errors) if squared_errors else 0.0
    
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Evaluate the regression model."""
        mse = self._calculate_mse(test_data)
        
        return {
            'mse': mse,
            'rmse': mse ** 0.5,
            'total_predictions': len(test_data),
            'coefficients': self.coefficients.copy()
        }


class TextClassificationModel(BaseAIModel):
    """A simple text classification model for demonstration."""
    
    def __init__(self, categories: List[str] = None):
        self.categories = categories or ['positive', 'negative', 'neutral']
        self.word_weights = defaultdict(float)
        self.training_count = 0
    
    def predict(self, input_data: Any) -> Any:
        """Predict sentiment of text."""
        if isinstance(input_data, dict):
            text = input_data.get('text', '')
        else:
            text = str(input_data)
        
        words = text.lower().split()
        
        # Calculate scores for each category
        scores = {}
        for category in self.categories:
            score = 0.0
            for word in words:
                score += self.word_weights.get(f"{word}_{category}", 0.0)
            scores[category] = score
        
        # Return category with highest score
        predicted_category = max(scores, key=scores.get)
        
        return {
            'category': predicted_category,
            'scores': scores,
            'confidence': (scores[predicted_category] - min(scores.values())) / (max(scores.values()) - min(scores.values()) + 0.001)
        }
    
    def train(self, training_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Train the text classifier."""
        self.training_count += 1
        
        learning_rate = 0.1
        
        for data_point in training_data:
            if 'input' in data_point and 'actual' in data_point:
                text = data_point['input'].get('text', '') if isinstance(data_point['input'], dict) else str(data_point['input'])
                actual_category = data_point['actual']
                
                words = text.lower().split()
                
                # Update weights for each word
                for word in words:
                    for category in self.categories:
                        target = 1.0 if category == actual_category else 0.0
                        current_weight = self.word_weights.get(f"{word}_{category}", 0.0)
                        
                        # Simple weight update
                        self.word_weights[f"{word}_{category}"] = current_weight + learning_rate * (target - current_weight)
        
        # Calculate accuracy
        accuracy = self._calculate_accuracy(training_data)
        
        return {
            'training_iteration': self.training_count,
            'accuracy': accuracy,
            'vocabulary_size': len(self.word_weights),
            'samples_processed': len(training_data)
        }
    
    def _calculate_accuracy(self, test_data: List[Dict[str, Any]]) -> float:
        """Calculate accuracy on test data."""
        if not test_data:
            return 0.0
        
        correct = 0
        for data_point in test_data:
            if 'input' in data_point and 'actual' in data_point:
                prediction = self.predict(data_point['input'])
                if prediction['category'] == data_point['actual']:
                    correct += 1
        
        return correct / len(test_data)
    
    def evaluate(self, test_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Evaluate the text classifier."""
        accuracy = self._calculate_accuracy(test_data)
        
        return {
            'accuracy': accuracy,
            'vocabulary_size': len(self.word_weights),
            'categories': len(self.categories),
            'training_iterations': self.training_count
        }