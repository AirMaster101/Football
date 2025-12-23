"""
Test runner for Football Analysis System
Runs all unit tests and generates coverage report.
"""

import unittest
import sys
import os

# Add parent directory to path to import modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import test modules
from test_models import TestDatabaseManager, TestMatchModel, TestDetectionModel
from test_analyzer import TestFootballAnalyzer, TestEventDetection


def create_test_suite():
    """Create a test suite with all test cases"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add model tests
    suite.addTest(loader.loadTestsFromTestCase(TestDatabaseManager))
    suite.addTest(loader.loadTestsFromTestCase(TestMatchModel))
    suite.addTest(loader.loadTestsFromTestCase(TestDetectionModel))
    
    # Add analyzer tests
    suite.addTest(loader.loadTestsFromTestCase(TestFootballAnalyzer))
    suite.addTest(loader.loadTestsFromTestCase(TestEventDetection))
    
    return suite


def run_tests():
    """Run all tests and return results"""
    # Create test suite
    suite = create_test_suite()
    
    # Create test runner
    runner = unittest.TextTestRunner(verbosity=2)
    
    # Run tests
    result = runner.run(suite)
    
    # Print summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print(f"{'='*60}")
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success rate: {((result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100):.1f}%")
    
    if result.failures:
        print(f"\nFAILURES ({len(result.failures)}):")
        for test, traceback in result.failures:
            print(f"- {test}")
    
    if result.errors:
        print(f"\nERRORS ({len(result.errors)}):")
        for test, traceback in result.errors:
            print(f"- {test}")
    
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)