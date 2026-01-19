#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2: Train SeismicPatch Model for BSR Detection

This script trains a SeismicPatch model using TensorFlow 2.x on the synthetic
data generated in Step 1. The model learns to distinguish BSR patterns from
non-BSR patterns.

Usage:
    python step2_train_model.py --train_data path/to/train.pkl --test_data path/to/test.pkl
"""

import os
import sys
import argparse
import pickle
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
from tensorflow.keras import mixed_precision

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)


def build_seismicpatchnet_tf2(input_shape=(112, 112, 1), num_classes=2,
                              dropout_rate=0.5, architecture_dict=None):
    """
    Build SeismicPatchNet model using TensorFlow 2.x
    
    Architecture consists of:
    - Initial conv layers for feature extraction
    - Fusion layers (perception layers) with multi-scale filters
    - Global pooling and dense layers for classification
    """
    
    def fusion_layer(x, output_size, convMM_size, convMM_num,
                    num_of_c11_1, conv1_size, conv1_num,
                    num_of_c11_2, conv2_size, conv2_num,
                    pool1_size, num_of_pool1c1_max, num_of_pool1c1_min,
                    pool2_size, num_of_pool2c1_max, num_of_pool2c1_min,
                    name="fusion"):
        """
        Fusion layer with multi-scale features:
        - 1x1 convolutions
        - 3x3, 5x5, 7x7 convolutions (factorized)
        - Max and min pooling
        """
        # 1x1 convolution
        convMM = layers.Conv2D(convMM_num, convMM_size, padding='same',
                              activation='relu', name=name+"_conv_MxM")(x)
        
        # Branch 1: factorized convolutions (size 1)
        conv1_11 = layers.Conv2D(num_of_c11_1, [1, 1], padding='same', activation='relu')(x)
        conv1 = layers.Conv2D(conv1_num, [conv1_size, 1], padding='same', activation='relu')(conv1_11)
        conv1 = layers.Conv2D(conv1_num, [1, conv1_size], padding='same',
                             activation='relu', name=name+"_conv_C1")(conv1)
        
        # Branch 2: factorized convolutions (size 2)
        conv2_11 = layers.Conv2D(num_of_c11_2, [1, 1], padding='same', activation='relu')(x)
        conv2 = layers.Conv2D(conv2_num, [conv2_size, 1], padding='same', activation='relu')(conv2_11)
        conv2 = layers.Conv2D(conv2_num, [1, conv2_size], padding='same',
                             activation='relu', name=name+"_conv_C2")(conv2)
        
        # Max pooling branch 1
        pool_1_max = layers.MaxPool2D(pool_size=[pool1_size, pool1_size],
                                     strides=1, padding='same')(x)
        pool_11_max = layers.Conv2D(num_of_pool1c1_max, [1, 1], padding='same',
                                   activation='relu')(pool_1_max)
        
        # Min pooling branch 1 (implemented as negative max pooling)
        pool_1_min = layers.Lambda(lambda x: -x)(x)
        pool_1_min = layers.MaxPool2D(pool_size=[pool1_size, pool1_size],
                                     strides=1, padding='same')(pool_1_min)
        pool_1_min = layers.Lambda(lambda x: -x)(pool_1_min)
        pool_11_min = layers.Conv2D(num_of_pool1c1_min, [1, 1], padding='same',
                                   activation='relu', name=name+"_pool1")(pool_1_min)
        
        # Max pooling branch 2
        pool_2_max = layers.MaxPool2D(pool_size=[pool2_size, pool2_size],
                                     strides=1, padding='same')(x)
        pool_21_max = layers.Conv2D(num_of_pool2c1_max, [1, 1], padding='same',
                                   activation='relu')(pool_2_max)
        
        # Min pooling branch 2
        pool_2_min = layers.Lambda(lambda x: -x)(x)
        pool_2_min = layers.MaxPool2D(pool_size=[pool2_size, pool2_size],
                                     strides=1, padding='same')(pool_2_min)
        pool_2_min = layers.Lambda(lambda x: -x)(pool_2_min)
        pool_21_min = layers.Conv2D(num_of_pool2c1_min, [1, 1], padding='same',
                                   activation='relu', name=name+"_pool2")(pool_2_min)
        
        # Concatenate all branches
        fused = layers.Concatenate(axis=-1)([convMM, conv1, conv2,
                                             pool_11_max, pool_11_min,
                                             pool_21_max, pool_21_min])
        
        return fused
    
    # Default architecture (optimized through random search)
    if architecture_dict is None:
        architecture_dict = {
            "conv0_filters": 64,
            "conv1_filters": 64,
            "conv2_filters": 192,
            "fusion_3": {
                "output_size": 256,
                "convMM_size": 1, "convMM_num": 50,
                "num_of_c11_1": 100, "conv1_size": 3, "conv1_num": 40,
                "num_of_c11_2": 100, "conv2_size": 5, "conv2_num": 40,
                "pool1_size": 3, "num_of_pool1c1_max": 60, "num_of_pool1c1_min": 60,
                "pool2_size": 5, "num_of_pool2c1_max": 3, "num_of_pool2c1_min": 3
            },
            "fusion_4": {
                "output_size": 448,
                "convMM_size": 1, "convMM_num": 80,
                "num_of_c11_1": 150, "conv1_size": 3, "conv1_num": 70,
                "num_of_c11_2": 150, "conv2_size": 5, "conv2_num": 70,
                "pool1_size": 3, "num_of_pool1c1_max": 120, "num_of_pool1c1_min": 120,
                "pool2_size": 5, "num_of_pool2c1_max": 4, "num_of_pool2c1_min": 4
            },
            "fusion_5": {
                "output_size": 512,
                "convMM_size": 1, "convMM_num": 100,
                "num_of_c11_1": 200, "conv1_size": 3, "conv1_num": 80,
                "num_of_c11_2": 200, "conv2_size": 5, "conv2_num": 80,
                "pool1_size": 3, "num_of_pool1c1_max": 120, "num_of_pool1c1_min": 120,
                "pool2_size": 5, "num_of_pool2c1_max": 6, "num_of_pool2c1_min": 6
            }
        }
    
    # Build model
    inputs = layers.Input(shape=input_shape, name='input')
    
    # Initial convolution layers
    x = layers.Conv2D(architecture_dict["conv0_filters"], [7, 7],
                     strides=2, padding='same', activation='relu', name='conv_0')(inputs)
    x = layers.MaxPool2D(pool_size=[3, 3], strides=2, padding='same')(x)
    
    x = layers.Conv2D(architecture_dict["conv1_filters"], [1, 1],
                     padding='same', activation='relu', name='conv_1')(x)
    
    x = layers.Conv2D(architecture_dict["conv2_filters"], [3, 3],
                     padding='same', activation='relu', name='conv_2')(x)
    x = layers.MaxPool2D(pool_size=[3, 3], strides=2, padding='same')(x)
    
    # Fusion layer 1
    x = fusion_layer(x, name='fusion_0', **architecture_dict["fusion_3"])
    
    # Fusion layer 2
    x = fusion_layer(x, name='fusion_1', **architecture_dict["fusion_4"])
    x = layers.MaxPool2D(pool_size=[3, 3], strides=2, padding='same')(x)
    
    # Fusion layer 3
    x = fusion_layer(x, name='fusion_2', **architecture_dict["fusion_5"])
    
    # Global average pooling
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Dropout
    x = layers.Dropout(dropout_rate)(x)
    
    # Output layer (force float32 for output when using mixed precision)
    outputs = layers.Dense(num_classes, activation='softmax', dtype='float32', name='output')(x)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='SeismicPatchNet')
    
    return model


def load_data(train_path, test_path):
    """Load training and test data"""
    print(f"Loading training data from: {train_path}")
    with open(train_path, 'rb') as f:
        train_data, train_labels, _ = pickle.load(f)
    
    print(f"Loading test data from: {test_path}")
    with open(test_path, 'rb') as f:
        test_data, test_labels, _ = pickle.load(f)
    
    print(f"Training data shape: {train_data.shape}")
    print(f"Test data shape: {test_data.shape}")
    print(f"Training labels shape: {train_labels.shape}")
    print(f"Test labels shape: {test_labels.shape}")
    
    return train_data, train_labels, test_data, test_labels


def train_model(model, train_data, train_labels, test_data, test_labels,
               output_dir, epochs=100, batch_size=64, learning_rate=1e-4):
    """Train the SeismicPatchNet model"""
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.TopKCategoricalAccuracy(k=1, name='top1_acc')]
    )
    
    # Print model summary
    model.summary()
    
    # Save model architecture
    try:
        keras.utils.plot_model(model, to_file=os.path.join(output_dir, 'model_architecture.png'),
                              show_shapes=True, dpi=150)
    except:
        print("Could not save model architecture plot")
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            os.path.join(output_dir, 'best_model.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=os.path.join(output_dir, 'logs'),
            histogram_freq=1
        )
    ]
    
    # Train model
    print("\nStarting training...")
    history = model.fit(
        train_data, train_labels,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(test_data, test_labels),
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(os.path.join(output_dir, 'final_model.h5'))
    
    # Save training history
    history_df = pd.DataFrame(history.history)
    history_df.to_csv(os.path.join(output_dir, 'training_history.csv'), index=False)
    
    # Plot training history
    plot_training_history(history.history, output_dir)
    
    # Evaluate on test set
    print("\n" + "="*70)
    print("FINAL EVALUATION ON TEST SET")
    print("="*70)
    test_loss, test_acc, test_top1 = model.evaluate(test_data, test_labels, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Top-1 Accuracy: {test_top1:.4f}")
    
    # Save evaluation results
    eval_results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'test_top1_accuracy': test_top1
    }
    eval_df = pd.DataFrame([eval_results])
    eval_df.to_csv(os.path.join(output_dir, 'evaluation_results.csv'), index=False)
    
    return model, history


def plot_training_history(history, output_dir):
    """Plot training history"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    axes[0].plot(history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title('Training and Validation Loss', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[1].plot(history['accuracy'], label='Training Accuracy', linewidth=2)
    axes[1].plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nTraining history plot saved to: {os.path.join(output_dir, 'training_history.png')}")


def main():
    parser = argparse.ArgumentParser(description='Train SeismicPatchNet for BSR Detection')
    parser.add_argument('--train_data', type=str, default=None,
                       help='Path to training data pickle file')
    parser.add_argument('--test_data', type=str, default=None,
                       help='Path to test data pickle file')
    parser.add_argument('--output_dir', type=str,
                       default='./trained_model',
                       help='Output directory for trained model')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--dropout_rate', type=float, default=0.5,
                       help='Dropout rate')
    
    args = parser.parse_args()
    
    # Auto-detect data files if not provided
    if args.train_data is None or args.test_data is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        synthetic_dir = os.path.join(script_dir, 'synthetic_data')
        
        if os.path.exists(synthetic_dir):
            files = sorted([f for f in os.listdir(synthetic_dir) if f.endswith('.pkl')])
            train_files = [f for f in files if 'Train' in f]
            test_files = [f for f in files if 'Test' in f]
            
            if train_files and test_files:
                args.train_data = os.path.join(synthetic_dir, train_files[-1])
                args.test_data = os.path.join(synthetic_dir, test_files[-1])
                print(f"Auto-detected training data: {args.train_data}")
                print(f"Auto-detected test data: {args.test_data}")
    
    if args.train_data is None or args.test_data is None:
        print("ERROR: Training and test data files not found!")
        print("Please run step1_generate_synthetic_data.py first or specify paths manually.")
        return
    
    # GPU and distribution strategy setup
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Found {len(gpus)} GPU(s): {[g.name for g in gpus]}")

            # Use MirroredStrategy for synchronous multi-GPU training
            try:
                strategy = tf.distribute.MirroredStrategy()
                print('Using MirroredStrategy with replicas:', strategy.num_replicas_in_sync)
            except Exception as e:
                print('Could not create MirroredStrategy, falling back to default strategy:', e)
                strategy = tf.distribute.get_strategy()

            # Enable mixed precision for faster GPU training (optional)
            try:
                mixed_precision.set_global_policy('mixed_float16')
                print('Mixed precision policy set to: mixed_float16')
            except Exception as e:
                print('Could not set mixed precision policy:', e)
        except RuntimeError as e:
            print(e)
            strategy = tf.distribute.get_strategy()
    else:
        print('No GPU found, using default strategy (CPU)')
        strategy = tf.distribute.get_strategy()
    
    # Load data
    train_data, train_labels, test_data, test_labels = load_data(args.train_data, args.test_data)
    
    # Build model inside distribution strategy scope
    # Build model inside distribution strategy scope
    print("\nBuilding SeismicPatchNet model...")
    with strategy.scope():
        model = build_seismicpatchnet_tf2(
            input_shape=(112, 112, 1),
            num_classes=2,
            dropout_rate=args.dropout_rate
        )
    
        # Train model
        print("\n" + "="*70)
        print("TRAINING SEISMICPATCHNET FOR BSR DETECTION")
        print("="*70)
        
        trained_model, history = train_model(
            model, train_data, train_labels, test_data, test_labels,
            args.output_dir, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate
        )
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    print(f"Model saved to: {args.output_dir}")
    print(f"\nNext step: Run step3_apply_to_seismic.py to apply the model to blake.sgy")


if __name__ == "__main__":
    main()
