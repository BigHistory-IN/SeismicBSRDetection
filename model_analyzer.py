#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Model Analysis Script

This script provides detailed analysis of the SeismicPatchNet model including:
- Parameter counts and breakdown
- Memory usage estimates
- Training requirements
- Model complexity metrics
- Performance estimates
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Skip pandas for now due to compatibility issues
PANDAS_AVAILABLE = False

# Add current directory to path to import the model
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    TF_AVAILABLE = True
except ImportError:
    print("Warning: TensorFlow not available. Some features will be limited.")
    TF_AVAILABLE = False

def bytes_to_human(bytes_val):
    """Convert bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.2f} PB"

def count_model_parameters(model):
    """Count total, trainable, and non-trainable parameters"""
    total_params = model.count_params()
    
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    non_trainable_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }

def estimate_model_memory(model, batch_size=32, precision='float32'):
    """Estimate model memory usage"""
    # Parameter memory
    param_count = model.count_params()
    if precision == 'float32':
        param_memory = param_count * 4  # 4 bytes per float32
    elif precision == 'float16':
        param_memory = param_count * 2  # 2 bytes per float16
    else:
        param_memory = param_count * 4  # default to float32
    
    # Activation memory (rough estimate)
    activation_memory = 0
    for layer in model.layers:
        if hasattr(layer, 'output_shape'):
            if isinstance(layer.output_shape, list):
                # Multiple outputs
                for shape in layer.output_shape:
                    if shape and len(shape) > 1:
                        layer_size = np.prod(shape[1:]) * batch_size
                        if precision == 'float32':
                            activation_memory += layer_size * 4
                        elif precision == 'float16':
                            activation_memory += layer_size * 2
                        else:
                            activation_memory += layer_size * 4
            else:
                # Single output
                if layer.output_shape and len(layer.output_shape) > 1:
                    layer_size = np.prod(layer.output_shape[1:]) * batch_size
                    if precision == 'float32':
                        activation_memory += layer_size * 4
                    elif precision == 'float16':
                        activation_memory += layer_size * 2
                    else:
                        activation_memory += layer_size * 4
    
    # Gradient memory (same as parameters for training)
    gradient_memory = param_memory
    
    # Optimizer memory (Adam uses 2x parameter memory)
    optimizer_memory = param_memory * 2
    
    return {
        'parameters': param_memory,
        'activations': activation_memory,
        'gradients': gradient_memory,
        'optimizer': optimizer_memory,
        'total_training': param_memory + activation_memory + gradient_memory + optimizer_memory,
        'total_inference': param_memory + activation_memory
    }

def calculate_model_flops(model, input_shape):
    """Estimate FLOPs for the model (rough calculation)"""
    total_flops = 0
    
    for layer in model.layers:
        layer_flops = 0
        
        if isinstance(layer, layers.Conv2D):
            # Conv2D FLOPs = output_height * output_width * kernel_height * kernel_width * input_channels * output_channels
            if hasattr(layer, 'output_shape') and layer.output_shape:
                output_h, output_w = layer.output_shape[1:3]
                kernel_h, kernel_w = layer.kernel_size
                input_channels = layer.input_shape[-1] if hasattr(layer, 'input_shape') else 1
                output_channels = layer.filters
                layer_flops = output_h * output_w * kernel_h * kernel_w * input_channels * output_channels
        
        elif isinstance(layer, layers.Dense):
            # Dense FLOPs = input_size * output_size
            if hasattr(layer, 'input_shape') and hasattr(layer, 'units'):
                input_size = layer.input_shape[-1] if layer.input_shape else 1
                output_size = layer.units
                layer_flops = input_size * output_size
        
        elif isinstance(layer, layers.GlobalAveragePooling2D):
            # Global pooling FLOPs = input_height * input_width * channels
            if hasattr(layer, 'input_shape') and layer.input_shape:
                input_h, input_w, channels = layer.input_shape[1:4]
                layer_flops = input_h * input_w * channels
        
        total_flops += layer_flops
    
    return total_flops

def analyze_layer_complexity(model):
    """Analyze complexity of each layer"""
    layer_analysis = []
    
    for i, layer in enumerate(model.layers):
        layer_info = {
            'layer_num': i,
            'layer_name': layer.name,
            'layer_type': type(layer).__name__,
            'input_shape': getattr(layer, 'input_shape', 'Unknown'),
            'output_shape': getattr(layer, 'output_shape', 'Unknown'),
            'parameters': layer.count_params(),
            'trainable_params': sum([tf.keras.backend.count_params(w) for w in layer.trainable_weights]),
        }
        
        # Add layer-specific information
        if isinstance(layer, layers.Conv2D):
            layer_info.update({
                'filters': layer.filters,
                'kernel_size': layer.kernel_size,
                'strides': layer.strides,
                'activation': layer.activation.__name__ if layer.activation else 'None'
            })
        elif isinstance(layer, layers.Dense):
            layer_info.update({
                'units': layer.units,
                'activation': layer.activation.__name__ if layer.activation else 'None'
            })
        elif isinstance(layer, layers.Dropout):
            layer_info.update({
                'dropout_rate': layer.rate
            })
        
        layer_analysis.append(layer_info)
    
    return layer_analysis

def estimate_training_requirements(model, dataset_size, epochs=100, batch_size=64):
    """Estimate training requirements"""
    # Memory per batch
    memory_info = estimate_model_memory(model, batch_size)
    
    # Training time estimates (very rough)
    steps_per_epoch = dataset_size // batch_size
    total_steps = steps_per_epoch * epochs
    
    # FLOP estimates
    flops_per_sample = calculate_model_flops(model, model.input_shape)
    flops_per_epoch = flops_per_sample * dataset_size
    total_flops = flops_per_epoch * epochs
    
    return {
        'steps_per_epoch': steps_per_epoch,
        'total_steps': total_steps,
        'memory_per_batch': memory_info,
        'flops_per_sample': flops_per_sample,
        'flops_per_epoch': flops_per_epoch,
        'total_flops': total_flops,
        'estimated_gpu_memory_gb': memory_info['total_training'] / (1024**3)
    }

def create_model_summary_report(model, save_dir='./model_analysis'):
    """Create comprehensive model analysis report"""
    
    os.makedirs(save_dir, exist_ok=True)
    report_file = os.path.join(save_dir, 'model_analysis_report.txt')
    
    with open(report_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("SEISMICPATCHNET MODEL ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        
        # Basic model info
        f.write("MODEL OVERVIEW\n")
        f.write("-" * 40 + "\n")
        f.write(f"Model name: {model.name}\n")
        f.write(f"Input shape: {model.input_shape}\n")
        f.write(f"Output shape: {model.output_shape}\n")
        f.write(f"Number of layers: {len(model.layers)}\n\n")
        
        # Parameter analysis
        params = count_model_parameters(model)
        f.write("PARAMETER ANALYSIS\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total parameters: {params['total']:,}\n")
        f.write(f"Trainable parameters: {params['trainable']:,}\n")
        f.write(f"Non-trainable parameters: {params['non_trainable']:,}\n")
        f.write(f"Parameter memory (FP32): {bytes_to_human(params['total'] * 4)}\n")
        f.write(f"Parameter memory (FP16): {bytes_to_human(params['total'] * 2)}\n\n")
        
        # Memory analysis
        memory_32 = estimate_model_memory(model, batch_size=32, precision='float32')
        memory_64 = estimate_model_memory(model, batch_size=64, precision='float32')
        
        f.write("MEMORY REQUIREMENTS\n")
        f.write("-" * 40 + "\n")
        f.write("Batch size 32 (FP32):\n")
        f.write(f"  Parameters: {bytes_to_human(memory_32['parameters'])}\n")
        f.write(f"  Activations: {bytes_to_human(memory_32['activations'])}\n")
        f.write(f"  Gradients: {bytes_to_human(memory_32['gradients'])}\n")
        f.write(f"  Optimizer: {bytes_to_human(memory_32['optimizer'])}\n")
        f.write(f"  Total training: {bytes_to_human(memory_32['total_training'])}\n")
        f.write(f"  Total inference: {bytes_to_human(memory_32['total_inference'])}\n\n")
        
        f.write("Batch size 64 (FP32):\n")
        f.write(f"  Total training: {bytes_to_human(memory_64['total_training'])}\n")
        f.write(f"  Total inference: {bytes_to_human(memory_64['total_inference'])}\n\n")
        
        # Training requirements
        train_req = estimate_training_requirements(model, 5000, epochs=100, batch_size=64)
        f.write("TRAINING ESTIMATES\n")
        f.write("-" * 40 + "\n")
        f.write(f"Dataset size: 5,000 samples\n")
        f.write(f"Epochs: 100\n")
        f.write(f"Batch size: 64\n")
        f.write(f"Steps per epoch: {train_req['steps_per_epoch']}\n")
        f.write(f"Total training steps: {train_req['total_steps']:,}\n")
        f.write(f"FLOPs per sample: {train_req['flops_per_sample']:,}\n")
        f.write(f"Total FLOPs: {train_req['total_flops']:.2e}\n")
        f.write(f"Estimated GPU memory: {train_req['estimated_gpu_memory_gb']:.2f} GB\n\n")
        
        # GPU recommendations
        f.write("HARDWARE RECOMMENDATIONS\n")
        f.write("-" * 40 + "\n")
        gpu_memory = train_req['estimated_gpu_memory_gb']
        if gpu_memory < 4:
            f.write("✓ Entry-level GPUs (4GB+): GTX 1650, RTX 3050\n")
        if gpu_memory < 8:
            f.write("✓ Mid-range GPUs (8GB+): RTX 3060, RTX 4060\n")
        if gpu_memory < 12:
            f.write("✓ High-end GPUs (12GB+): RTX 3080, RTX 4070 Ti\n")
        else:
            f.write("⚠ Requires high-end GPU with 16GB+ VRAM\n")
        
        f.write(f"\nYour RTX 4060 (8GB) should handle batch size 64 comfortably.\n\n")
        
        # Performance tips
        f.write("OPTIMIZATION TIPS\n")
        f.write("-" * 40 + "\n")
        f.write("• Use mixed precision (FP16) to reduce memory by ~50%\n")
        f.write("• Reduce batch size if out of memory\n")
        f.write("• Use gradient accumulation for larger effective batch sizes\n")
        f.write("• Enable GPU memory growth to avoid allocation issues\n")
        f.write("• Monitor GPU utilization with nvidia-smi\n")
    
    print(f"Model analysis report saved to: {report_file}")
    return report_file

def plot_model_architecture(model, save_dir='./model_analysis'):
    """Create visualization plots"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Layer-wise parameter distribution
    layer_data = analyze_layer_complexity(model)
    
    try:
        # Plot parameter distribution
        plt.figure(figsize=(12, 8))
        
        # Subplot 1: Parameters by layer
        plt.subplot(2, 2, 1)
        params = [layer['parameters'] for layer in layer_data]
        plt.bar(range(len(params)), params)
        plt.xlabel('Layer Index')
        plt.ylabel('Parameters')
        plt.title('Parameters by Layer')
        
        # Subplot 2: Memory usage breakdown
        plt.subplot(2, 2, 2)
        memory_info = estimate_model_memory(model, batch_size=64)
        memory_components = ['Parameters', 'Activations', 'Gradients', 'Optimizer']
        memory_values = [
            memory_info['parameters'],
            memory_info['activations'], 
            memory_info['gradients'],
            memory_info['optimizer']
        ]
        plt.pie(memory_values, labels=memory_components, autopct='%1.1f%%')
        plt.title('Memory Usage Breakdown (Training)')
        
        # Subplot 3: Layer types
        plt.subplot(2, 2, 3)
        layer_types = [layer['layer_type'] for layer in layer_data]
        unique_types, counts = np.unique(layer_types, return_counts=True)
        plt.bar(unique_types, counts)
        plt.xlabel('Layer Type')
        plt.ylabel('Count')
        plt.title('Layer Type Distribution')
        plt.xticks(rotation=45)
        
        # Subplot 4: Parameter distribution
        plt.subplot(2, 2, 4)
        param_ranges = ['0-1K', '1K-10K', '10K-100K', '100K+'] 
        param_counts = [0, 0, 0, 0]
        for p in params:
            if p == 0:
                continue
            elif p < 1000:
                param_counts[0] += 1
            elif p < 10000:
                param_counts[1] += 1  
            elif p < 100000:
                param_counts[2] += 1
            else:
                param_counts[3] += 1
        plt.bar(param_ranges, param_counts)
        plt.xlabel('Parameter Range')
        plt.ylabel('Layer Count')
        plt.title('Layers by Parameter Count')
        
        plt.tight_layout()
        plot_file = os.path.join(save_dir, 'model_analysis_plots.png')
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Model analysis plots saved to: {plot_file}")
        
    except Exception as e:
        print(f"Could not generate plots: {e}")
    
    # Save layer analysis as text file
    txt_file = os.path.join(save_dir, 'layer_analysis.txt')
    with open(txt_file, 'w') as f:
        f.write("Layer Analysis\n")
        f.write("=" * 50 + "\n\n")
        for layer in layer_data:
            f.write(f"Layer {layer['layer_num']}: {layer['layer_name']}\n")
            f.write(f"  Type: {layer['layer_type']}\n")
            f.write(f"  Parameters: {layer['parameters']:,}\n")
            f.write(f"  Trainable: {layer['trainable_params']:,}\n")
            f.write(f"  Input shape: {layer['input_shape']}\n")
            f.write(f"  Output shape: {layer['output_shape']}\n")
            f.write("\n")
    print(f"Layer analysis saved to: {txt_file}")

def main():
    """Main analysis function"""
    if not TF_AVAILABLE:
        print("TensorFlow is required for model analysis. Please install it first.")
        return
    
    # Import the model building function
    try:
        from step2_train_model_1 import build_seismicpatchnet_tf2
    except ImportError:
        print("Could not import model from step2_train_model_1.py")
        print("Make sure the file exists and is in the same directory.")
        return
    
    print("Building SeismicPatchNet model for analysis...")
    
    # Build the model
    model = build_seismicpatchnet_tf2(
        input_shape=(112, 112, 1),
        num_classes=2,
        dropout_rate=0.5
    )
    
    print("Model built successfully!")
    print("\nQuick Summary:")
    print("-" * 50)
    
    # Quick parameter summary
    params = count_model_parameters(model)
    print(f"Total parameters: {params['total']:,}")
    print(f"Trainable parameters: {params['trainable']:,}")
    
    # Quick memory estimate
    memory = estimate_model_memory(model, batch_size=64)
    print(f"Training memory (batch=64): {bytes_to_human(memory['total_training'])}")
    print(f"Inference memory (batch=64): {bytes_to_human(memory['total_inference'])}")
    
    # Training estimates
    train_req = estimate_training_requirements(model, 5000)
    print(f"Estimated GPU memory needed: {train_req['estimated_gpu_memory_gb']:.2f} GB")
    
    print(f"\nRTX 4060 compatibility: {'✓ Compatible' if train_req['estimated_gpu_memory_gb'] < 7 else '⚠ May need optimization'}")
    
    # Generate full report
    print("\nGenerating comprehensive analysis...")
    report_file = create_model_summary_report(model)
    
    # Generate plots
    plot_model_architecture(model)
    
    # Model summary
    print("\n" + "="*80)
    print("TENSORFLOW MODEL SUMMARY")
    print("="*80)
    model.summary()
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("Files generated:")
    print("• model_analysis/model_analysis_report.txt")
    print("• model_analysis/model_analysis_plots.png") 
    print("• model_analysis/layer_analysis.csv")
    print("\nTo monitor GPU usage during training:")
    print("python gpu_monitor.py")

if __name__ == "__main__":
    main()