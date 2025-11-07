import os
import sys
import importlib

def setup_environment():
    """Setup proper environment paths and handle imports"""
    # Add project root to Python path
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.append(project_root)
    
    return project_root

def safe_import(module_name, class_name=None):
    """Safely import modules with error handling"""
    try:
        module = importlib.import_module(module_name)
        if class_name:
            return getattr(module, class_name)
        return module
    except ImportError as e:
        print(f"Warning: Could not import {module_name}.{class_name if class_name else ''}: {e}")
        return None

# Setup environment when this module is imported
setup_environment()