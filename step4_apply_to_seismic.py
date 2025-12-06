#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3: Apply Trained Model to Real Seismic Data (blake.sgy)

This script applies the trained SeismicPatchNet model to real seismic data to detect BSRs.
It processes the seismic data in a sliding window fashion and generates prediction maps.

Usage:
    python step3_apply_to_seismic.py --model_path ./trained_model/best_model.h5 --seismic_file blake.sgy
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import pickle

import tensorflow as tf
from tensorflow import keras

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
sys.path.append(os.path.join(parent_dir, 'libs'))

# Import segyio for seismic data reading
try:
    import segyio
except ImportError:
    print("Installing segyio...")
    os.system("pip install segyio")
    import segyio


# Helper functions (implemented directly to avoid dependency issues)
def Square_Sampling(ndarray, square_size=None):
    """
    Resample ndarray (not 1d) to (square_size x square_size).
    """
    from skimage.transform import resize
    if square_size is None:
        square_size = np.max(ndarray.shape)
    new_ndarray = resize(ndarray, (square_size, square_size), 
                        mode='reflect', anti_aliasing=True, preserve_range=True)
    return new_ndarray


def Statistics_Data_Scale(input_data, scale=0.99, Zero_Centralization=True):
    """Determine data scale of overwhelming majority data"""
    input_data = np.array(input_data)
    # Viz X Percentage of the data:
    delta = 1 - scale
    lower, upper = np.percentile(input_data, [100*delta*0.5, 100*(1-delta*0.5)])
    filtered_data = input_data[(input_data >= lower) & (input_data <= upper)]
    minLUT = filtered_data.min()
    maxLUT = filtered_data.max()
    # Viz 0-Centralization:
    if Zero_Centralization:
        if (np.abs(maxLUT) > np.abs(minLUT)) and minLUT*maxLUT<0:
            minLUT = -maxLUT     # larger scale the better
        if (np.abs(maxLUT) < np.abs(minLUT)) and minLUT*maxLUT<0:
            maxLUT = -minLUT
    return minLUT, maxLUT


def read_seismic_data(segy_file):
    """Read seismic data from SEG-Y file"""
    print(f"Reading seismic data from: {segy_file}")
    
    with segyio.open(segy_file, ignore_geometry=True) as f:
        # Read all traces
        n_traces = f.tracecount
        n_samples = len(f.trace[0])
        
        print(f"Number of traces: {n_traces}")
        print(f"Number of samples per trace: {n_samples}")
        
        # Read data
        data = np.zeros((n_traces, n_samples))
        for i in tqdm(range(n_traces), desc="Reading traces"):
            data[i, :] = f.trace[i]
        
        # Transpose to (samples, traces) for conventional seismic display
        data = data.T
        
        print(f"Seismic data shape: {data.shape}")
        
        # Get sample interval (in microseconds)
        try:
            dt = segyio.tools.dt(f) / 1000  # Convert to milliseconds
            print(f"Sample interval: {dt} ms")
        except:
            dt = 2  # Default
            print(f"Using default sample interval: {dt} ms")
    
    return data, dt


def standardize_seismic(source_data, method="Keep Polarity", feature_range=(-1, 1), SourceData_Bound=None):
    """
    Standardize seismic data.
    
    Args:
        source_data: the input seismic_data
        method: standardization method
        feature_range: target range for standardization
        SourceData_Bound: optional preset boundary
    
    Returns:
        seismic_scaled: standardized seismic data
    """
    print("Standardizing seismic data...")
    
    seismic_data = np.copy(source_data)
    
    if SourceData_Bound is None:
        max_value = np.max(seismic_data)
        min_value = np.min(seismic_data)
    else:
        max_value = SourceData_Bound[0]
        min_value = SourceData_Bound[1]
        seismic_data[seismic_data > max_value] = max_value
        seismic_data[seismic_data < min_value] = min_value
    
    symmetric_bound = 0
    # Scenario 1: the data is polarity
    if method == "Keep Polarity" and max_value * min_value < 0:
        scale_factor = feature_range[1]
        # determine the symmetric boundary:
        if max_value >= -min_value:
            symmetric_bound = max_value
        else:
            symmetric_bound = -min_value
        # standardization
        seismic_scaled = seismic_data / symmetric_bound * scale_factor
    # Scenario 2: conventional normalization
    else:
        print(f"\nCaution: the seismic data is normalized between feature range: {feature_range}")
        seismic_std = (seismic_data - min_value) / (max_value - min_value)
        seismic_scaled = seismic_std * (max(feature_range) - min(feature_range)) + min(feature_range)
    
    return seismic_scaled


def extract_patches(data, patch_size=112, stride=56):
    """
    Extract overlapping patches from seismic data
    
    Args:
        data: seismic data (samples, traces)
        patch_size: size of square patches
        stride: stride for sliding window
    
    Returns:
        patches: array of patches
        positions: list of (row, col) positions for each patch
    """
    n_samples, n_traces = data.shape
    
    patches = []
    positions = []
    
    # Calculate number of patches
    n_rows = (n_samples - patch_size) // stride + 1
    n_cols = (n_traces - patch_size) // stride + 1
    
    print(f"Extracting patches with size={patch_size}, stride={stride}")
    print(f"Number of patches: {n_rows} x {n_cols} = {n_rows * n_cols}")
    
    for i in tqdm(range(0, n_samples - patch_size + 1, stride), desc="Extracting patches"):
        for j in range(0, n_traces - patch_size + 1, stride):
            patch = data[i:i+patch_size, j:j+patch_size]
            
            # Resample to 112x112 if needed
            if patch.shape[0] != 112 or patch.shape[1] != 112:
                patch = Square_Sampling(patch, square_size=112)
            
            patches.append(patch)
            positions.append((i, j))
    
    patches = np.array(patches).reshape(-1, 112, 112, 1)
    
    print(f"Extracted patches shape: {patches.shape}")
    
    return patches, positions


def predict_bsr(model, patches, batch_size=64):
    """
    Predict BSR probability for patches
    
    Args:
        model: trained Keras model
        patches: array of patches (N, 112, 112, 1)
        batch_size: batch size for prediction
    
    Returns:
        predictions: BSR probabilities for each patch
    """
    print(f"Predicting BSR for {len(patches)} patches...")
    
    predictions = model.predict(patches, batch_size=batch_size, verbose=1)
    
    # Extract BSR probability (class 1)
    bsr_prob = predictions[:, 1]
    
    return bsr_prob


def create_prediction_map(predictions, positions, data_shape, patch_size=112, stride=56):
    """
    Create prediction map from patch predictions
    
    Args:
        predictions: BSR probabilities for each patch
        positions: positions of patches
        data_shape: original seismic data shape
        patch_size: size of patches
        stride: stride used for extraction
    
    Returns:
        prediction_map: 2D array of BSR probabilities
        count_map: 2D array of overlap counts (for averaging)
    """
    print("Creating prediction map...")
    
    n_samples, n_traces = data_shape
    prediction_map = np.zeros((n_samples, n_traces))
    count_map = np.zeros((n_samples, n_traces))
    
    for pred, (i, j) in tqdm(zip(predictions, positions), total=len(predictions)):
        prediction_map[i:i+patch_size, j:j+patch_size] += pred
        count_map[i:i+patch_size, j:j+patch_size] += 1
    
    # Average overlapping predictions
    prediction_map = np.divide(prediction_map, count_map,
                              out=np.zeros_like(prediction_map),
                              where=count_map != 0)
    
    return prediction_map, count_map


def plot_results(seismic_data, prediction_map, output_dir, dt=2,
                inline_number=None, cmap_file=None):
    """Plot seismic data with BSR predictions"""
    
    if cmap_file is None:
        cmap_file = os.path.join(parent_dir, 'libs', 'Red_white_dkblue.rgb')
    
    # Load colormap
    if os.path.exists(cmap_file):
        cmapArray = pd.read_csv(cmap_file, header=None)
        from matplotlib.colors import LinearSegmentedColormap
        X = np.c_[cmapArray, np.ones(len(cmapArray))]
        seismic_cmap = LinearSegmentedColormap.from_list('seismic_cmap', X)
    else:
        seismic_cmap = 'seismic'
    
    n_samples, n_traces = seismic_data.shape
    
    # Time axis (milliseconds)
    time = np.arange(n_samples) * dt
    
    # Trace axis
    traces = np.arange(n_traces)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    
    # Calculate data scale for visualization
    minLUT, maxLUT = Statistics_Data_Scale(seismic_data, scale=0.99,
                                          Zero_Centralization=True)
    
    # Plot 1: Original seismic data
    im1 = axes[0].imshow(seismic_data, aspect='auto', cmap=seismic_cmap,
                        vmin=minLUT, vmax=maxLUT, interpolation='bilinear',
                        extent=[0, n_traces, time[-1], time[0]])
    axes[0].set_xlabel('Trace Number', fontsize=12)
    axes[0].set_ylabel('Two-Way Time (ms)', fontsize=12)
    title = 'Seismic Data'
    if inline_number:
        title += f' - Inline {inline_number}'
    axes[0].set_title(title, fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='Amplitude')
    
    # Plot 2: BSR probability map
    im2 = axes[1].imshow(prediction_map, aspect='auto', cmap='hot',
                        vmin=0, vmax=1, interpolation='bilinear',
                        extent=[0, n_traces, time[-1], time[0]])
    axes[1].set_xlabel('Trace Number', fontsize=12)
    axes[1].set_ylabel('Two-Way Time (ms)', fontsize=12)
    axes[1].set_title('BSR Probability Map', fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='BSR Probability')
    
    # Plot 3: Seismic data with BSR overlay
    axes[2].imshow(seismic_data, aspect='auto', cmap=seismic_cmap,
                  vmin=minLUT, vmax=maxLUT, interpolation='bilinear',
                  extent=[0, n_traces, time[-1], time[0]])
    
    # Overlay BSR predictions (threshold at 0.7)
    bsr_mask = prediction_map > 0.7
    im3 = axes[2].imshow(np.ma.masked_where(~bsr_mask, prediction_map),
                        aspect='auto', cmap='hot', alpha=0.6,
                        vmin=0, vmax=1, interpolation='bilinear',
                        extent=[0, n_traces, time[-1], time[0]])
    axes[2].set_xlabel('Trace Number', fontsize=12)
    axes[2].set_ylabel('Two-Way Time (ms)', fontsize=12)
    axes[2].set_title('Seismic Data with BSR Detection (Threshold = 0.7)',
                     fontsize=14, fontweight='bold')
    plt.colorbar(im3, ax=axes[2], label='BSR Probability')
    
    plt.tight_layout()
    
    # Save figure
    output_file = os.path.join(output_dir, 'bsr_detection_results.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nResults saved to: {output_file}")
    
    plt.close()
    
    return output_file


def save_results(prediction_map, positions, predictions, output_dir):
    """Save prediction results"""
    
    # Save prediction map
    map_file = os.path.join(output_dir, 'bsr_prediction_map.npy')
    np.save(map_file, prediction_map)
    print(f"Prediction map saved to: {map_file}")
    
    # Save patch predictions and positions
    results = {
        'positions': positions,
        'predictions': predictions
    }
    results_file = os.path.join(output_dir, 'patch_predictions.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(results, f)
    print(f"Patch predictions saved to: {results_file}")
    
    # Save statistics
    stats = {
        'mean_bsr_probability': np.mean(predictions),
        'max_bsr_probability': np.max(predictions),
        'min_bsr_probability': np.min(predictions),
        'std_bsr_probability': np.std(predictions),
        'percent_high_probability': np.sum(predictions > 0.7) / len(predictions) * 100
    }
    stats_df = pd.DataFrame([stats])
    stats_file = os.path.join(output_dir, 'prediction_statistics.csv')
    stats_df.to_csv(stats_file, index=False)
    print(f"Statistics saved to: {stats_file}")
    
    print("\nPrediction Statistics:")
    print(f"  Mean BSR Probability: {stats['mean_bsr_probability']:.4f}")
    print(f"  Max BSR Probability: {stats['max_bsr_probability']:.4f}")
    print(f"  Min BSR Probability: {stats['min_bsr_probability']:.4f}")
    print(f"  Std BSR Probability: {stats['std_bsr_probability']:.4f}")
    print(f"  High Probability Areas (>0.7): {stats['percent_high_probability']:.2f}%")


def main():
    parser = argparse.ArgumentParser(description='Apply SeismicPatchNet to Seismic Data')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model (.h5 file)')
    parser.add_argument('--seismic_file', type=str, default='blake.sgy',
                       help='Path to seismic SEG-Y file')
    parser.add_argument('--output_dir', type=str, default='./bsr_predictions',
                       help='Output directory for predictions')
    parser.add_argument('--patch_size', type=int, default=112,
                       help='Patch size for prediction')
    parser.add_argument('--stride', type=int, default=56,
                       help='Stride for sliding window (smaller = more overlap, slower)')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for prediction')
    
    args = parser.parse_args()
    
    # Auto-detect model if not provided
    if args.model_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(script_dir, 'trained_model')
        best_model = os.path.join(model_dir, 'best_model.h5')
        final_model = os.path.join(model_dir, 'final_model.h5')
        
        if os.path.exists(best_model):
            args.model_path = best_model
        elif os.path.exists(final_model):
            args.model_path = final_model
        
        if args.model_path:
            print(f"Auto-detected model: {args.model_path}")
    
    if args.model_path is None or not os.path.exists(args.model_path):
        print("ERROR: Model file not found!")
        print("Please run step2_train_model.py first or specify model path manually.")
        return
    
    # Check if seismic file exists
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(args.seismic_file):
        seismic_file = os.path.join(script_dir, args.seismic_file)
    else:
        seismic_file = args.seismic_file
    
    if not os.path.exists(seismic_file):
        print(f"ERROR: Seismic file not found: {seismic_file}")
        return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("\n" + "="*70)
    print("APPLYING SEISMICPATCHNET TO SEISMIC DATA FOR BSR DETECTION")
    print("="*70)
    
    # Load model
    print(f"\nLoading model from: {args.model_path}")
    model = keras.models.load_model(args.model_path)
    print("Model loaded successfully")
    
    # Read seismic data
    print("\n" + "-"*70)
    seismic_data, dt = read_seismic_data(seismic_file)
    
    # Standardize seismic data
    print("\n" + "-"*70)
    seismic_data_std = standardize_seismic(seismic_data)
    
    # Extract patches
    print("\n" + "-"*70)
    patches, positions = extract_patches(seismic_data_std, args.patch_size, args.stride)
    
    # Predict BSR
    print("\n" + "-"*70)
    predictions = predict_bsr(model, patches, args.batch_size)
    
    # Create prediction map
    print("\n" + "-"*70)
    prediction_map, count_map = create_prediction_map(
        predictions, positions, seismic_data.shape, args.patch_size, args.stride
    )
    
    # Save results
    print("\n" + "-"*70)
    save_results(prediction_map, positions, predictions, args.output_dir)
    
    # Plot results
    print("\n" + "-"*70)
    plot_results(seismic_data, prediction_map, args.output_dir, dt)
    
    print("\n" + "="*70)
    print("BSR DETECTION COMPLETE")
    print("="*70)
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
