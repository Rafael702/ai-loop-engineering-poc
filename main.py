"""
Main entry point for AI Loop Engineering POC examples
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from ai_loop_engineering.examples import (
    active_learning_loop_example,
    feedback_loop_example,
    continuous_learning_loop_example,
    adaptive_learning_loop_example,
    multi_objective_loop_example,
    monitored_learning_loop_example
)


def main():
    """Run all examples sequentially"""
    print("🚀 AI Loop Engineering POC - Examples Runner")
    print("=" * 50)
    
    examples = [
        ("Active Learning Loop", active_learning_loop_example),
        ("Feedback Loop", feedback_loop_example),
        ("Continuous Learning Loop", continuous_learning_loop_example),
        ("Adaptive Learning Loop", adaptive_learning_loop_example),
        ("Multi-Objective Loop", multi_objective_loop_example),
        ("Monitored Learning Loop", monitored_learning_loop_example),
    ]
    
    for name, example_func in examples:
        print(f"\n📊 Running: {name}")
        print("-" * 40)
        try:
            example_func()
            print(f"✅ {name} completed successfully")
        except Exception as e:
            print(f"❌ {name} failed: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 All examples completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()