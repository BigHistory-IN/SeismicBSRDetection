#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 (Variant): Random Architecture Search for SeismicPatchNet

This script performs a random search over the hyperparameters and topology
of the SeismicPatchNet model to find the optimal architecture.
It explores:
- Number of filters in initial layers
- Output sizes of fusion layers
- Internal distribution of filters within fusion layers (1x1 vs 3x3 vs pooling etc.)
- Kernel sizes and pooling sizes

Results are saved to a CSV file.
"""

import os
import sys
import argparse
import pickle
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import mixed_precision

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

# ============================================================================
#                               Model Builder
# ============================================================================

def build_seismicpatchnet_tf2(input_shape=(112, 112, 1), num_classes=2,
                              dropout_rate=0.5, architecture_dict=None):
    """
    Build SeismicPatchNet model using TensorFlow 2.x
    (Same as step2_train_model_1.py but accepts dynamic architecture_dict)
    """
    
    def fusion_layer(x, output_size, convMM_size, convMM_num,
                    num_of_c11_1, conv1_size, conv1_num,
                    num_of_c11_2, conv2_size, conv2_num,
                    pool1_size, num_of_pool1c1_max, num_of_pool1c1_min,
                    pool2_size, num_of_pool2c1_max, num_of_pool2c1_min,
                    name="fusion"):
        # 1x1 convolution
        convMM = layers.Conv2D(convMM_num, convMM_size, padding='same',
                              activation='relu', name=name+"_conv_MxM")(x)
        
        # Branch 1
        conv1_11 = layers.Conv2D(num_of_c11_1, [1, 1], padding='same', activation='relu')(x)
        conv1 = layers.Conv2D(conv1_num, [conv1_size, 1], padding='same', activation='relu')(conv1_11)
        conv1 = layers.Conv2D(conv1_num, [1, conv1_size], padding='same',
                             activation='relu', name=name+"_conv_C1")(conv1)
        
        # Branch 2
        conv2_11 = layers.Conv2D(num_of_c11_2, [1, 1], padding='same', activation='relu')(x)
        conv2 = layers.Conv2D(conv2_num, [conv2_size, 1], padding='same', activation='relu')(conv2_11)
        conv2 = layers.Conv2D(conv2_num, [1, conv2_size], padding='same',
                             activation='relu', name=name+"_conv_C2")(conv2)
        
        # Pooling Branch 1
        pool_1_max = layers.MaxPool2D(pool_size=[pool1_size, pool1_size],
                                     strides=1, padding='same')(x)
        pool_11_max = layers.Conv2D(num_of_pool1c1_max, [1, 1], padding='same',
                                   activation='relu')(pool_1_max)
        
        pool_1_min = layers.Lambda(lambda x: -x)(x)
        pool_1_min = layers.MaxPool2D(pool_size=[pool1_size, pool1_size],
                                     strides=1, padding='same')(pool_1_min)
        pool_1_min = layers.Lambda(lambda x: -x)(pool_1_min)
        pool_11_min = layers.Conv2D(num_of_pool1c1_min, [1, 1], padding='same',
                                   activation='relu', name=name+"_pool1")(pool_1_min)
        
        # Pooling Branch 2
        pool_2_max = layers.MaxPool2D(pool_size=[pool2_size, pool2_size],
                                     strides=1, padding='same')(x)
        pool_21_max = layers.Conv2D(num_of_pool2c1_max, [1, 1], padding='same',
                                   activation='relu')(pool_2_max)
        
        pool_2_min = layers.Lambda(lambda x: -x)(x)
        pool_2_min = layers.MaxPool2D(pool_size=[pool2_size, pool2_size],
                                     strides=1, padding='same')(pool_2_min)
        pool_2_min = layers.Lambda(lambda x: -x)(pool_2_min)
        pool_21_min = layers.Conv2D(num_of_pool2c1_min, [1, 1], padding='same',
                                   activation='relu', name=name+"_pool2")(pool_2_min)
        
        # Concatenate
        fused = layers.Concatenate(axis=-1)([convMM, conv1, conv2,
                                             pool_11_max, pool_11_min,
                                             pool_21_max, pool_21_min])
        return fused

    inputs = layers.Input(shape=input_shape, name='input')
    
    # Conv0
    x = layers.Conv2D(architecture_dict["conv0_filters"], [7, 7],
                     strides=2, padding='same', activation='relu', name='conv_0')(inputs)
    x = layers.MaxPool2D(pool_size=[3, 3], strides=2, padding='same')(x)
    
    # Conv1 (fixed 1x1 usually)
    x = layers.Conv2D(architecture_dict["conv1_filters"], [1, 1],
                     padding='same', activation='relu', name='conv_1')(x)
    
    # Conv2
    x = layers.Conv2D(architecture_dict["conv2_filters"], [3, 3],
                     padding='same', activation='relu', name='conv_2')(x)
    x = layers.MaxPool2D(pool_size=[3, 3], strides=2, padding='same')(x)
    
    # Fusions
    x = fusion_layer(x, name='fusion_0', **architecture_dict["fusion_3"])
    x = fusion_layer(x, name='fusion_1', **architecture_dict["fusion_4"])
    x = layers.MaxPool2D(pool_size=[3, 3], strides=2, padding='same')(x)
    x = fusion_layer(x, name='fusion_2', **architecture_dict["fusion_5"])
    
    # Output
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32', name='output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name='SeismicPatchNet')
    return model

# ============================================================================
#                            Architecture Generator
# ============================================================================

def generate_random_architecture():
    """
    Generate a random architecture dictionary following the user's specified ranges.
    """
    
    # Ranges
    convMM_range = [1, 2] # Kernel size for 1x1 branch (usually 1)
    convCX_range = [3, 4, 5, 6, 7] # Kernel sizes for conv branches
    pool_range = [2, 3, 4, 5] # Kernel sizes for pool branches
    
    output_size_conv0_range = [32, 256]
    output_size_conv2_range = [32, 256]
    output_size_ranges = [
        [128, 640], # fusion 3
        [128, 640], # fusion 4
        [128, 640]  # fusion 5
    ]
    
    arch = {}
    
    # Initial layers
    arch["conv0_filters"] = int(np.random.randint(output_size_conv0_range[0], output_size_conv0_range[1]))
    arch["conv1_filters"] = int(arch["conv0_filters"]) # Usually kept similar or fixed
    arch["conv2_filters"] = int(np.random.randint(output_size_conv2_range[0], output_size_conv2_range[1]))
    
    # Fusion layers
    fusion_names = ["fusion_3", "fusion_4", "fusion_5"]
    
    for i, name in enumerate(fusion_names):
        out_range = output_size_ranges[i]
        total_output = np.random.randint(out_range[0], out_range[1])
        
        # We need to distribute 'total_output' into 7 branches:
        # 1. convMM (1x1)
        # 2. conv1 (size A)
        # 3. conv2 (size B)
        # 4. pool1_max
        # 5. pool1_min
        # 6. pool2_max
        # 7. pool2_min
        
        # Generate random specific filters
        # Use Dirichlet distribution or random splits to sum to total_output
        splits = np.random.dirichlet(np.ones(7)) 
        filters = np.floor(splits * total_output).astype(int)
        
        # Ensure at least 1 filter per branch
        filters = np.maximum(filters, 1)
        
        # Adjust last one to match sum exactly (though slight deviation is fine)
        # We will just use the generated filters, the sum will be close to target.
        
        params = {}
        params["output_size"] = int(np.sum(filters)) # Real sum
        
        # Branch 1: 1x1 Conv
        params["convMM_size"] = 1
        params["convMM_num"] = int(filters[0])
        
        # Branch 2: Factorized Conv A
        params["conv1_size"] = int(np.random.choice(convCX_range))
        params["conv1_num"] = int(filters[1])
        params["num_of_c11_1"] = int(filters[1] * 1.5) # Intermediate 1x1 usually larger
        
        # Branch 3: Factorized Conv B
        params["conv2_size"] = int(np.random.choice(convCX_range))
        while params["conv2_size"] == params["conv1_size"]:
             params["conv2_size"] = int(np.random.choice(convCX_range)) # Try different size
        params["conv2_num"] = int(filters[2])
        params["num_of_c11_2"] = int(filters[2] * 1.5)
        
        # Pooling branches
        params["pool1_size"] = int(np.random.choice(pool_range))
        params["num_of_pool1c1_max"] = int(filters[3])
        params["num_of_pool1c1_min"] = int(filters[4])
        
        params["pool2_size"] = int(np.random.choice(pool_range))
        while params["pool2_size"] == params["pool1_size"]:
             params["pool2_size"] = int(np.random.choice(pool_range))
        params["num_of_pool2c1_max"] = int(filters[5])
        params["num_of_pool2c1_min"] = int(filters[6])
        
        arch[name] = params
        
    return arch

def count_params(arch):
    # Simple heuristic or build model to count. Building is safer.
    return 0

# ============================================================================
#                               Main Search
# ============================================================================

def load_data(train_path, test_path):
    print(f"Loading training data from: {train_path}")
    with open(train_path, 'rb') as f:
        train_data, train_labels, _ = pickle.load(f)
    print(f"Loading test data from: {test_path}")
    with open(test_path, 'rb') as f:
        test_data, test_labels, _ = pickle.load(f)
    return train_data, train_labels, test_data, test_labels

def main():
    parser = argparse.ArgumentParser(description='Random Architecture Search for SeismicPatchNet')
    parser.add_argument('--num_trials', type=int, default=50, help='Number of architectures to try')
    parser.add_argument('--epochs_per_trial', type=int, default=15, help='Epochs to train each trial')
    parser.add_argument('--train_data', type=str, default=None)
    parser.add_argument('--test_data', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='./architecture_search')
    args = parser.parse_args()
    
    # Distribution Strategy
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            strategy = tf.distribute.MirroredStrategy()
            mixed_precision.set_global_policy('mixed_float16')
        except Exception as e:
            strategy = tf.distribute.get_strategy()
    else:
        strategy = tf.distribute.get_strategy()

    # Data Loading (Auto-detect if needed)
    if args.train_data is None:
        synthetic_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'synthetic_data')
        files = sorted([f for f in os.listdir(synthetic_dir) if f.endswith('.pkl')])
        train_files = [f for f in files if 'Train' in f]
        test_files = [f for f in files if 'Test' in f]
        if train_files and test_files:
            args.train_data = os.path.join(synthetic_dir, train_files[-1])
            args.test_data = os.path.join(synthetic_dir, test_files[-1])
            
    train_data, train_labels, test_data, test_labels = load_data(args.train_data, args.test_data)
    
    os.makedirs(args.output_dir, exist_ok=True)
    results_file = os.path.join(args.output_dir, 'search_results.csv')
    
    results = []
    best_acc = 0.0
    
    print(f"\nStarting Random Search for {args.num_trials} trials...")
    
    for i in range(args.num_trials):
        print(f"\n" + "="*50)
        print(f"TRIAL {i+1}/{args.num_trials}")
        print("="*50)
        
        # 1. Generate Architecture
        arch = generate_random_architecture()
        
        # 2. Build & Train
        tf.keras.backend.clear_session()
        
        try:
            with strategy.scope():
                model = build_seismicpatchnet_tf2(
                    input_shape=(112, 112, 1),
                    num_classes=2,
                    architecture_dict=arch
                )
                
                model.compile(
                    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
                    loss='categorical_crossentropy',
                    metrics=['accuracy']
                )
            
            # Count params
            trainable_count = np.sum([keras.backend.count_params(w) for w in model.trainable_weights])
            print(f"Model Parameters: {trainable_count/1e6:.2f} M")
            
            # Train
            history = model.fit(
                train_data, train_labels,
                batch_size=64,
                epochs=args.epochs_per_trial,
                validation_data=(test_data, test_labels),
                callbacks=[EarlyStopping(patience=3, restore_best_weights=True)],
                verbose=1
            )
            
            # Evaluate
            val_loss, val_acc = model.evaluate(test_data, test_labels, verbose=0)
            print(f"Validation Accuracy: {val_acc:.4f}")
            
            # Record
            result = {
                'trial': i+1,
                'val_accuracy': val_acc,
                'val_loss': val_loss,
                'params_M': trainable_count/1e6,
                'architecture': json.dumps(arch)
            }
            results.append(result)
            
            # Save CSV
            pd.DataFrame(results).to_csv(results_file, index=False)
            
            # Save Best
            if val_acc > best_acc:
                print(f"New Best Model! ({val_acc:.4f} > {best_acc:.4f})")
                best_acc = val_acc
                model.save(os.path.join(args.output_dir, 'best_model.h5'))
                with open(os.path.join(args.output_dir, 'best_arch.json'), 'w') as f:
                    json.dump(arch, f, indent=4)
                    
        except Exception as e:
            print(f"Trial failed: {e}")
            continue

    print(f"\nSearch Complete. Best Accuracy: {best_acc:.4f}")
    print(f"Results saved to {results_file}")

if __name__ == "__main__":
    main()
