#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU Usage Testing Script

This script tests GPU detection, memory usage, and performance.
Run this to verify TensorFlow can use your GPU.
"""

import time
import numpy as np
import psutil
import os

def test_tensorflow_gpu():
    """Test TensorFlow GPU detection and basic operations"""
    print("="*70)
    print("TENSORFLOW GPU TEST")
    print("="*70)
    
    try:
        import tensorflow as tf
        print(f"✓ TensorFlow version: {tf.__version__}")
        print(f"✓ Built with CUDA: {tf.test.is_built_with_cuda()}")
        
        # List all devices
        print("\nAvailable devices:")
        for device in tf.config.list_physical_devices():
            print(f"  {device.device_type}: {device.name}")
        
        # GPU-specific tests
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"\n✓ Found {len(gpus)} GPU(s)")
            for i, gpu in enumerate(gpus):
                print(f"  GPU {i}: {gpu.name}")
                
                # Get GPU details if available
                try:
                    gpu_details = tf.config.experimental.get_device_details(gpu)
                    if gpu_details:
                        print(f"    Details: {gpu_details}")
                except:
                    pass
            
            # Test memory growth setting
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print("✓ GPU memory growth enabled")
            except Exception as e:
                print(f"⚠ Could not enable memory growth: {e}")
            
            # Test GPU device name
            try:
                gpu_name = tf.test.gpu_device_name()
                if gpu_name:
                    print(f"✓ GPU device name: {gpu_name}")
                else:
                    print("⚠ No GPU device name found")
            except Exception as e:
                print(f"⚠ Error getting GPU device name: {e}")
                
        else:
            print("❌ No GPUs detected")
            print("   Current TensorFlow build appears to be CPU-only")
            
    except ImportError:
        print("❌ TensorFlow not installed")
        return False
    except Exception as e:
        print(f"❌ TensorFlow error: {e}")
        return False
    
    return len(gpus) > 0 if 'gpus' in locals() else False


def test_gpu_computation():
    """Test actual GPU computation performance"""
    print("\n" + "="*70)
    print("GPU COMPUTATION TEST")
    print("="*70)
    
    try:
        import tensorflow as tf
        
        # Create test data
        matrix_size = 2000
        print(f"Testing matrix multiplication ({matrix_size}x{matrix_size})...")
        
        # CPU test
        print("\nCPU Test:")
        with tf.device('/CPU:0'):
            a_cpu = tf.random.normal([matrix_size, matrix_size])
            b_cpu = tf.random.normal([matrix_size, matrix_size])
            
            start_time = time.time()
            c_cpu = tf.matmul(a_cpu, b_cpu)
            cpu_time = time.time() - start_time
            print(f"  CPU Time: {cpu_time:.3f} seconds")
        
        # GPU test
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print("\nGPU Test:")
            with tf.device('/GPU:0'):
                a_gpu = tf.random.normal([matrix_size, matrix_size])
                b_gpu = tf.random.normal([matrix_size, matrix_size])
                
                start_time = time.time()
                c_gpu = tf.matmul(a_gpu, b_gpu)
                gpu_time = time.time() - start_time
                print(f"  GPU Time: {gpu_time:.3f} seconds")
                print(f"  Speedup: {cpu_time/gpu_time:.2f}x")
        else:
            print("\nGPU Test: Skipped (no GPU available)")
            
    except Exception as e:
        print(f"❌ Computation test failed: {e}")


def test_mixed_precision():
    """Test mixed precision training"""
    print("\n" + "="*70)
    print("MIXED PRECISION TEST")
    print("="*70)
    
    try:
        import tensorflow as tf
        from tensorflow.keras import mixed_precision
        
        # Test mixed precision policy
        print("Current policy:", mixed_precision.global_policy().name)
        
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                mixed_precision.set_global_policy('mixed_float16')
                print("✓ Mixed precision policy set to: mixed_float16")
                
                # Test simple model with mixed precision
                with tf.device('/GPU:0'):
                    model = tf.keras.Sequential([
                        tf.keras.layers.Dense(64, activation='relu', dtype='float32'),
                        tf.keras.layers.Dense(32, activation='relu'),  # Uses mixed precision
                        tf.keras.layers.Dense(1, activation='sigmoid', dtype='float32')  # Output layer
                    ])
                    
                    # Test forward pass
                    x = tf.random.normal([100, 10])
                    y = model(x)
                    print(f"✓ Mixed precision forward pass successful, output dtype: {y.dtype}")
                    
            except Exception as e:
                print(f"⚠ Mixed precision test failed: {e}")
        else:
            print("Mixed precision test: Skipped (no GPU available)")
            
    except ImportError:
        print("❌ Mixed precision not available")
    except Exception as e:
        print(f"❌ Mixed precision error: {e}")


def show_gpu_monitoring_commands():
    """Show commands to monitor GPU usage"""
    print("\n" + "="*70)
    print("GPU MONITORING COMMANDS")
    print("="*70)
    
    print("To monitor GPU usage in real-time, use these commands:")
    print("\n1. Basic GPU status:")
    print("   nvidia-smi")
    
    print("\n2. Continuous monitoring (updates every 1 second):")
    print("   nvidia-smi -l 1")
    
    print("\n3. Monitor specific GPU metrics:")
    print("   nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv -l 1")
    
    print("\n4. Watch GPU memory usage:")
    print("   watch -n 1 nvidia-smi")
    
    print("\n5. Python script to monitor during training:")
    print("""
import subprocess
import threading
import time

def monitor_gpu():
    while True:
        result = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total', 
                               '--format=csv,noheader,nounits'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"GPU Usage: {result.stdout.strip()}")
        time.sleep(2)

# Start monitoring in background
monitor_thread = threading.Thread(target=monitor_gpu, daemon=True)
monitor_thread.start()
""")


def show_system_info():
    """Show system information relevant to GPU usage"""
    print("\n" + "="*70)
    print("SYSTEM INFORMATION")
    print("="*70)
    
    # CPU info
    print(f"CPU cores: {psutil.cpu_count()}")
    print(f"Memory: {psutil.virtual_memory().total / (1024**3):.1f} GB")
    
    # Python environment
    import sys
    print(f"Python: {sys.version}")
    print(f"Python executable: {sys.executable}")
    
    # CUDA environment variables
    cuda_vars = ['CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'TF_FORCE_GPU_ALLOW_GROWTH']
    print("\nCUDA Environment Variables:")
    for var in cuda_vars:
        value = os.environ.get(var, 'Not set')
        print(f"  {var}: {value}")


def main():
    """Run all GPU tests"""
    print("GPU USAGE TESTING SCRIPT")
    print("This script tests TensorFlow GPU detection and performance")
    
    show_system_info()
    has_gpu = test_tensorflow_gpu()
    test_gpu_computation()
    test_mixed_precision()
    show_gpu_monitoring_commands()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    if has_gpu:
        print("✓ GPU support detected and working")
        print("  Your TensorFlow can use GPU acceleration")
        print("  Run 'nvidia-smi -l 1' in another terminal to monitor usage")
    else:
        print("❌ No GPU support detected")
        print("  Install GPU-enabled TensorFlow:")
        print("  conda install -c conda-forge tensorflow cudatoolkit=12.1 cudnn=8.9")
    
    print("\nTo test GPU usage during model training:")
    print("1. Run 'nvidia-smi -l 1' in a separate terminal")
    print("2. Run your training script")
    print("3. Watch GPU utilization and memory usage")


if __name__ == "__main__":
    main()