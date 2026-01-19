#!/usr/bin/env python3
"""
Simple Model Parameter Calculator

Calculates model parameters and memory requirements without requiring
a working TensorFlow installation.
"""

import numpy as np

def calculate_seismicpatch_params():
    """Calculate SeismicPatchNet parameters manually based on architecture"""
    
    print("="*70)
    print("SEISMICPATCHNET PARAMETER ANALYSIS")
    print("="*70)
    
    total_params = 0
    layer_details = []
    
    # Input: (112, 112, 1)
    input_h, input_w, input_c = 112, 112, 1
    
    # Conv_0: 7x7, 64 filters, stride=2 -> (56, 56, 64)
    conv0_params = (7 * 7 * input_c * 64) + 64  # weights + bias
    total_params += conv0_params
    layer_details.append(("Conv_0 (7x7, 64 filters)", conv0_params, "(112,112,1) -> (56,56,64)"))
    
    # MaxPool: 3x3, stride=2 -> (28, 28, 64)
    current_h, current_w, current_c = 28, 28, 64
    layer_details.append(("MaxPool_1 (3x3)", 0, "(56,56,64) -> (28,28,64)"))
    
    # Conv_1: 1x1, 64 filters -> (28, 28, 64)
    conv1_params = (1 * 1 * current_c * 64) + 64
    total_params += conv1_params
    layer_details.append(("Conv_1 (1x1, 64 filters)", conv1_params, "(28,28,64) -> (28,28,64)"))
    
    # Conv_2: 3x3, 192 filters -> (28, 28, 192)
    conv2_params = (3 * 3 * 64 * 192) + 192
    total_params += conv2_params
    current_c = 192
    layer_details.append(("Conv_2 (3x3, 192 filters)", conv2_params, "(28,28,64) -> (28,28,192)"))
    
    # MaxPool: 3x3, stride=2 -> (14, 14, 192)
    current_h, current_w = 14, 14
    layer_details.append(("MaxPool_2 (3x3)", 0, "(28,28,192) -> (14,14,192)"))
    
    # Fusion Layer 0 (simplified calculation)
    # Multiple branches with convolutions and pooling
    fusion0_params = 0
    
    # Branch 1: 1x1 conv (50 filters)
    fusion0_params += (1 * 1 * current_c * 50) + 50
    
    # Branch 2: 1x1 -> 3x1 -> 1x3 (100->40->40)
    fusion0_params += (1 * 1 * current_c * 100) + 100  # 1x1
    fusion0_params += (3 * 1 * 100 * 40) + 40          # 3x1
    fusion0_params += (1 * 3 * 40 * 40) + 40           # 1x3
    
    # Branch 3: 1x1 -> 5x1 -> 1x5 (100->40->40)
    fusion0_params += (1 * 1 * current_c * 100) + 100  # 1x1
    fusion0_params += (5 * 1 * 100 * 40) + 40          # 5x1  
    fusion0_params += (1 * 5 * 40 * 40) + 40           # 1x5
    
    # Pool branches (1x1 convs after pooling)
    fusion0_params += (1 * 1 * current_c * 60) + 60    # max pool branch
    fusion0_params += (1 * 1 * current_c * 60) + 60    # min pool branch
    fusion0_params += (1 * 1 * current_c * 3) + 3      # max pool branch 2
    fusion0_params += (1 * 1 * current_c * 3) + 3      # min pool branch 2
    
    total_params += fusion0_params
    current_c = 50 + 40 + 40 + 60 + 60 + 3 + 3  # 256 output channels
    layer_details.append(("Fusion_0 (multi-branch)", fusion0_params, f"(14,14,192) -> (14,14,{current_c})"))
    
    # Fusion Layer 1 (similar structure but larger)
    fusion1_params = 0
    
    # Branch calculations (80, 150->70->70, 150->70->70, 120, 120, 4, 4)
    fusion1_params += (1 * 1 * current_c * 80) + 80
    fusion1_params += (1 * 1 * current_c * 150) + 150 + (3 * 1 * 150 * 70) + 70 + (1 * 3 * 70 * 70) + 70
    fusion1_params += (1 * 1 * current_c * 150) + 150 + (5 * 1 * 150 * 70) + 70 + (1 * 5 * 70 * 70) + 70
    fusion1_params += (1 * 1 * current_c * 120) + 120
    fusion1_params += (1 * 1 * current_c * 120) + 120
    fusion1_params += (1 * 1 * current_c * 4) + 4
    fusion1_params += (1 * 1 * current_c * 4) + 4
    
    total_params += fusion1_params
    current_c = 80 + 70 + 70 + 120 + 120 + 4 + 4  # 448 output channels
    layer_details.append(("Fusion_1 (multi-branch)", fusion1_params, f"(14,14,256) -> (14,14,{current_c})"))
    
    # MaxPool: 3x3, stride=2 -> (7, 7, 448)
    current_h, current_w = 7, 7
    layer_details.append(("MaxPool_3 (3x3)", 0, f"(14,14,{current_c}) -> (7,7,{current_c})"))
    
    # Fusion Layer 2 (largest)
    fusion2_params = 0
    
    # Branch calculations (100, 200->80->80, 200->80->80, 120, 120, 6, 6)
    fusion2_params += (1 * 1 * current_c * 100) + 100
    fusion2_params += (1 * 1 * current_c * 200) + 200 + (3 * 1 * 200 * 80) + 80 + (1 * 3 * 80 * 80) + 80
    fusion2_params += (1 * 1 * current_c * 200) + 200 + (5 * 1 * 200 * 80) + 80 + (1 * 5 * 80 * 80) + 80
    fusion2_params += (1 * 1 * current_c * 120) + 120
    fusion2_params += (1 * 1 * current_c * 120) + 120
    fusion2_params += (1 * 1 * current_c * 6) + 6
    fusion2_params += (1 * 1 * current_c * 6) + 6
    
    total_params += fusion2_params
    current_c = 100 + 80 + 80 + 120 + 120 + 6 + 6  # 512 output channels
    layer_details.append(("Fusion_2 (multi-branch)", fusion2_params, f"(7,7,448) -> (7,7,{current_c})"))
    
    # Global Average Pooling: (7, 7, 512) -> (1, 1, 512)
    layer_details.append(("GlobalAvgPool", 0, f"(7,7,{current_c}) -> (1,1,{current_c})"))
    
    # Dense output: 512 -> 2 classes
    dense_params = (current_c * 2) + 2
    total_params += dense_params
    layer_details.append(("Dense (output)", dense_params, f"({current_c},) -> (2,)"))
    
    return total_params, layer_details

def calculate_memory_requirements(total_params, batch_size=64):
    """Calculate memory requirements"""
    
    # Parameter memory (FP32)
    param_memory_fp32 = total_params * 4  # 4 bytes per float32
    param_memory_fp16 = total_params * 2  # 2 bytes per float16
    
    # Rough activation memory estimate (very conservative)
    # Assumes we keep intermediate activations for backprop
    activation_memory = batch_size * (
        112 * 112 * 1 * 4 +     # Input
        56 * 56 * 64 * 4 +      # Conv0 output
        28 * 28 * 64 * 4 +      # Conv1 output  
        28 * 28 * 192 * 4 +     # Conv2 output
        14 * 14 * 192 * 4 +     # After maxpool
        14 * 14 * 256 * 4 +     # Fusion0 output
        14 * 14 * 448 * 4 +     # Fusion1 output
        7 * 7 * 448 * 4 +       # After maxpool
        7 * 7 * 512 * 4 +       # Fusion2 output
        512 * 4 +               # After global pool
        2 * 4                   # Output
    )
    
    # Training memory components
    gradient_memory = param_memory_fp32  # Same as parameters
    optimizer_memory = param_memory_fp32 * 2  # Adam uses 2x (momentum + RMSprop)
    
    total_training_memory = param_memory_fp32 + activation_memory + gradient_memory + optimizer_memory
    total_inference_memory = param_memory_fp32 + activation_memory
    
    return {
        'param_memory_fp32': param_memory_fp32,
        'param_memory_fp16': param_memory_fp16,
        'activation_memory': activation_memory,
        'gradient_memory': gradient_memory,
        'optimizer_memory': optimizer_memory,
        'total_training': total_training_memory,
        'total_inference': total_inference_memory
    }

def bytes_to_human(bytes_val):
    """Convert bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.2f} PB"

def main():
    print("SeismicPatchNet Model Analysis")
    print("(Manual calculation - no TensorFlow required)")
    
    # Calculate parameters
    total_params, layer_details = calculate_seismicpatch_params()
    
    print(f"\nTOTAL PARAMETERS: {total_params:,}")
    print(f"Parameter memory (FP32): {bytes_to_human(total_params * 4)}")
    print(f"Parameter memory (FP16): {bytes_to_human(total_params * 2)}")
    
    print(f"\nLAYER BREAKDOWN:")
    print("-" * 70)
    for name, params, shape_info in layer_details:
        if params > 0:
            print(f"{name:<30} {params:>10,} params  {shape_info}")
        else:
            print(f"{name:<30} {'No params':>10}  {shape_info}")
    
    # Memory analysis for different batch sizes
    print(f"\nMEMORY REQUIREMENTS:")
    print("-" * 70)
    
    for batch_size in [16, 32, 64, 128]:
        memory = calculate_memory_requirements(total_params, batch_size)
        print(f"\nBatch size {batch_size}:")
        print(f"  Parameters: {bytes_to_human(memory['param_memory_fp32'])}")
        print(f"  Activations: {bytes_to_human(memory['activation_memory'])}")
        print(f"  Training total: {bytes_to_human(memory['total_training'])}")
        print(f"  Inference total: {bytes_to_human(memory['total_inference'])}")
    
    # GPU compatibility
    memory_64 = calculate_memory_requirements(total_params, 64)
    gpu_memory_gb = memory_64['total_training'] / (1024**3)
    
    print(f"\nGPU COMPATIBILITY:")
    print("-" * 70)
    print(f"Training memory needed (batch=64): {gpu_memory_gb:.2f} GB")
    
    if gpu_memory_gb < 4:
        print("✓ Compatible with entry-level GPUs (4GB+)")
    elif gpu_memory_gb < 8:
        print("✓ Compatible with mid-range GPUs (8GB+)")
        print("✓ Your RTX 4060 (8GB) should work well")
    elif gpu_memory_gb < 16:
        print("⚠ Requires high-end GPU (16GB+)")
    else:
        print("❌ Requires enterprise GPU (24GB+)")
    
    # Training estimates
    print(f"\nTRAINING ESTIMATES:")
    print("-" * 70)
    dataset_size = 5000
    epochs = 100
    batch_size = 64
    steps_per_epoch = dataset_size // batch_size
    total_steps = steps_per_epoch * epochs
    
    print(f"Dataset: {dataset_size:,} samples")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Steps per epoch: {steps_per_epoch}")
    print(f"Total training steps: {total_steps:,}")
    
    # Performance tips
    print(f"\nOPTIMIZATION TIPS:")
    print("-" * 70)
    print("• Use mixed precision (FP16) to reduce memory by ~50%")
    print("• Start with batch size 32 if 64 doesn't fit")
    print("• Monitor GPU utilization with: nvidia-smi -l 1")
    print("• Enable GPU memory growth in TensorFlow")

if __name__ == "__main__":
    main()