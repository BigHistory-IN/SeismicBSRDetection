#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Predict BSR on a Specific Inline

This script extracts a specific inline from the seismic data and applies
the trained SeismicPatch model to predict BSRs.

Usage:
    python predict_inline.py --inline 88
    python predict_inline.py --inline 88 --stride 7 --threshold 0.6
"""

import os
import sys
import argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras

# Import segyio for seismic data reading
try:
    import segyio
except ImportError:
    print("Installing segyio...")
    os.system("pip install segyio")
    import segyio


# Helper functions
def Square_Sampling(ndarray, square_size=None):
    """Resample ndarray (not 1d) to (square_size x square_size)."""
    from skimage.transform import resize
    if square_size is None:
        square_size = np.max(ndarray.shape)
    new_ndarray = resize(ndarray, (square_size, square_size), 
                        mode='reflect', anti_aliasing=True, preserve_range=True)
    return new_ndarray


def Statistics_Data_Scale(input_data, scale=0.99, Zero_Centralization=True):
    """Determine data scale of overwhelming majority data"""
    input_data = np.array(input_data)
    delta = 1 - scale
    lower, upper = np.percentile(input_data, [100*delta*0.5, 100*(1-delta*0.5)])
    filtered_data = input_data[(input_data >= lower) & (input_data <= upper)]
    minLUT = filtered_data.min()
    maxLUT = filtered_data.max()
    if Zero_Centralization:
        if (np.abs(maxLUT) > np.abs(minLUT)) and minLUT*maxLUT<0:
            minLUT = -maxLUT
        if (np.abs(maxLUT) < np.abs(minLUT)) and minLUT*maxLUT<0:
            maxLUT = -minLUT
    return minLUT, maxLUT


def standardize_seismic(source_data, method="Keep Polarity", feature_range=(-1, 1)):
    """Standardize seismic data."""
    seismic_data = np.copy(source_data)
    max_value = np.max(seismic_data)
    min_value = np.min(seismic_data)
    
    if method == "Keep Polarity" and max_value * min_value < 0:
        scale_factor = feature_range[1]
        symmetric_bound = max_value if max_value >= -min_value else -min_value
        seismic_scaled = seismic_data / symmetric_bound * scale_factor
    else:
        seismic_std = (seismic_data - min_value) / (max_value - min_value)
        seismic_scaled = seismic_std * (max(feature_range) - min(feature_range)) + min(feature_range)
    
    return seismic_scaled


def read_inline_from_segy(segy_file, inline_number):
    """
    Read a specific inline from SEG-Y file.
    
    Returns:
        inline_data: 2D array (samples, crosslines)
        dt: sample interval in ms
        xline_numbers: crossline numbers
    """
    print(f"Reading inline {inline_number} from: {segy_file}")
    
    with segyio.open(segy_file, ignore_geometry=False) as f:
        # Get inline/crossline info
        try:
            inlines = f.ilines
            crosslines = f.xlines
            
            print(f"Available inlines: {inlines[0]} to {inlines[-1]}")
            print(f"Available crosslines: {crosslines[0]} to {crosslines[-1]}")
            
            if inline_number not in inlines:
                print(f"WARNING: Inline {inline_number} not found in structured data.")
                print("Attempting to read with ignore_geometry=True...")
                return read_inline_unstructured(segy_file, inline_number)
            
            # Read the inline
            inline_data = f.iline[inline_number]
            n_samples, n_crosslines = inline_data.shape
            
            print(f"Inline {inline_number} shape: {inline_data.shape}")
            print(f"  Samples: {n_samples}")
            print(f"  Crosslines: {n_crosslines}")
            
            # Get sample interval
            try:
                dt = segyio.tools.dt(f) / 1000  # Convert to milliseconds
            except:
                dt = 2  # Default
            
            return inline_data.T, dt, crosslines  # Transpose to (samples, traces)
            
        except Exception as e:
            print(f"Error reading structured data: {e}")
            print("Attempting to read with ignore_geometry=True...")
            return read_inline_unstructured(segy_file, inline_number)


def read_inline_unstructured(segy_file, inline_number):
    """Read inline from unstructured SEG-Y by filtering traces."""
    print(f"Reading inline {inline_number} from unstructured SEG-Y...")
    
    with segyio.open(segy_file, ignore_geometry=True) as f:
        n_traces = f.tracecount
        n_samples = len(f.trace[0])
        
        # Find traces matching the inline number
        inline_traces = []
        xline_numbers = []
        
        print("Scanning traces for inline numbers...")
        for i in tqdm(range(n_traces), desc="Scanning"):
            # Try different byte locations for inline number
            # Standard locations: bytes 189-192 (inline) and 193-196 (crossline)
            try:
                trace_inline = f.header[i][segyio.TraceField.INLINE_3D]
                if trace_inline == inline_number:
                    inline_traces.append(f.trace[i])
                    xline_numbers.append(f.header[i][segyio.TraceField.CROSSLINE_3D])
            except:
                pass
        
        if not inline_traces:
            print(f"ERROR: No traces found for inline {inline_number}")
            # Fallback: extract traces based on position
            print("Using fallback: extracting central section of data")
            traces_per_inline = 100  # Estimate
            start_trace = (inline_number - 1) * traces_per_inline
            end_trace = min(start_trace + traces_per_inline, n_traces)
            
            inline_data = np.zeros((n_samples, end_trace - start_trace))
            for i, trace_idx in enumerate(range(start_trace, end_trace)):
                inline_data[:, i] = f.trace[trace_idx]
            
            xline_numbers = list(range(len(inline_data[0])))
        else:
            inline_data = np.array(inline_traces).T
            print(f"Found {len(inline_traces)} traces for inline {inline_number}")
        
        try:
            dt = segyio.tools.dt(f) / 1000
        except:
            dt = 2
        
        return inline_data, dt, xline_numbers


def extract_patches(data, patch_size=112, stride=56):
    """Extract overlapping patches from inline data."""
    n_samples, n_traces = data.shape
    patches = []
    positions = []
    
    n_rows = (n_samples - patch_size) // stride + 1
    n_cols = (n_traces - patch_size) // stride + 1
    
    print(f"Extracting patches...")
    print(f"  Patch size: {patch_size}x{patch_size}")
    print(f"  Stride: {stride}")
    print(f"  Number of patches: {n_rows * n_cols}")
    
    for i in range(0, n_samples - patch_size + 1, stride):
        for j in range(0, n_traces - patch_size + 1, stride):
            patch = data[i:i+patch_size, j:j+patch_size]
            
            if patch.shape[0] != 112 or patch.shape[1] != 112:
                patch = Square_Sampling(patch, square_size=112)
            
            patches.append(patch)
            positions.append((i, j))
    
    patches = np.array(patches).reshape(-1, 112, 112, 1)
    return patches, positions


def predict_bsr(model, patches, batch_size=64):
    """Predict BSR probability for patches."""
    print(f"\nPredicting BSR on {len(patches)} patches...")
    predictions = model.predict(patches, batch_size=batch_size, verbose=1)
    # Get probability of BSR class (assuming class 1 is BSR)
    bsr_prob = predictions[:, 1]
    return bsr_prob


def reconstruct_prediction_map(predictions, positions, data_shape, patch_size=112, stride=56):
    """Reconstruct full prediction map from patch predictions."""
    n_samples, n_traces = data_shape
    prediction_map = np.zeros((n_samples, n_traces))
    count_map = np.zeros((n_samples, n_traces))
    
    print("\nReconstructing prediction map...")
    for pred, (i, j) in zip(predictions, positions):
        prediction_map[i:i+patch_size, j:j+patch_size] += pred
        count_map[i:i+patch_size, j:j+patch_size] += 1
    
    # Average overlapping predictions
    count_map[count_map == 0] = 1
    prediction_map = prediction_map / count_map
    
    return prediction_map


def plot_inline_with_bsr(seismic_data, prediction_map, dt, inline_number, 
                         output_path, threshold=0.5):
    """Create visualization of inline with BSR predictions."""
    n_samples, n_traces = seismic_data.shape
    
    # Load seismic colormap
    try:
        cmap_file = "../libs/Red_white_dkblue.rgb"
        if os.path.exists(cmap_file):
            from matplotlib.colors import ListedColormap
            cmap_data = np.loadtxt(cmap_file)
            seismic_cmap = ListedColormap(cmap_data/255.0)
        else:
            seismic_cmap = 'seismic'
    except:
        seismic_cmap = 'seismic'
    
    # Create figure
    fig, axes = plt.subplots(4, 1, figsize=(16, 16))
    
    # Time axis
    time = np.arange(n_samples) * dt
    traces = np.arange(n_traces)
    
    # Calculate data scale
    minLUT, maxLUT = Statistics_Data_Scale(seismic_data, scale=0.99, 
                                          Zero_Centralization=True)
    
    # Plot 1: Original seismic
    im1 = axes[0].imshow(seismic_data, aspect='auto', cmap=seismic_cmap,
                        vmin=minLUT, vmax=maxLUT, interpolation='bilinear',
                        extent=[0, n_traces, time[-1], time[0]])
    axes[0].set_xlabel('Crossline Number', fontsize=12)
    axes[0].set_ylabel('Two-Way Time (ms)', fontsize=12)
    axes[0].set_title(f'Seismic Data - Inline {inline_number}', 
                     fontsize=14, fontweight='bold')
    plt.colorbar(im1, ax=axes[0], label='Amplitude')
    
    # Plot 2: BSR probability
    im2 = axes[1].imshow(prediction_map, aspect='auto', cmap='hot',
                        vmin=0, vmax=1, interpolation='bilinear',
                        extent=[0, n_traces, time[-1], time[0]])
    axes[1].set_xlabel('Crossline Number', fontsize=12)
    axes[1].set_ylabel('Two-Way Time (ms)', fontsize=12)
    axes[1].set_title(f'BSR Probability - Inline {inline_number}', 
                     fontsize=14, fontweight='bold')
    plt.colorbar(im2, ax=axes[1], label='BSR Probability')
    
    # Plot 3: Overlay - plot only max probability > 0.5 per crossline
    axes[2].imshow(seismic_data, aspect='auto', cmap=seismic_cmap,
                  vmin=minLUT, vmax=maxLUT, interpolation='bilinear',
                  extent=[0, n_traces, time[-1], time[0]])
    
    # For each crossline, find max probability and plot only if > threshold
    crossline_positions = []
    time_positions = []
    prob_values = []
    
    for trace_idx in range(n_traces):
        trace_probs = prediction_map[:, trace_idx]
        max_prob = np.max(trace_probs)
        if max_prob > threshold:
            max_idx = np.argmax(trace_probs)
            crossline_positions.append(trace_idx)
            time_positions.append(time[max_idx])
            prob_values.append(max_prob)
    
    # Overlay BSR detections (only max per crossline) as thick green points
    if len(crossline_positions) > 0:
        scatter = axes[2].scatter(crossline_positions, time_positions, 
                                 c=prob_values, cmap='Greens', 
                                 s=20, alpha=0.8, edgecolors='darkgreen', linewidth=1,
                                 vmin=threshold, vmax=1, marker='o')
        plt.colorbar(scatter, ax=axes[2], label='BSR Probability')
    
    axes[2].set_xlabel('Crossline Number', fontsize=12)
    axes[2].set_ylabel('Two-Way Time (ms)', fontsize=12)
    axes[2].set_title(f'Seismic with BSR Detection - Max Prob per Crossline (threshold={threshold}) - Inline {inline_number}', 
                     fontsize=14, fontweight='bold')
    
    # Plot 4: BSR detections only (no seismic background)
    axes[3].set_facecolor('white')
    axes[3].set_xlim(0, n_traces)
    axes[3].set_ylim(time[-1], time[0])
    
    if len(crossline_positions) > 0:
        scatter2 = axes[3].scatter(crossline_positions, time_positions, 
                                  c=prob_values, cmap='Greens', 
                                  s=100, alpha=0.8, edgecolors='darkgreen', linewidth=1,
                                  vmin=threshold, vmax=1, marker='o')
        plt.colorbar(scatter2, ax=axes[3], label='BSR Probability')
    
    axes[3].set_xlabel('Crossline Number', fontsize=12)
    axes[3].set_ylabel('Two-Way Time (ms)', fontsize=12)
    axes[3].set_title(f'BSR Detection Only - Max Prob per Crossline (threshold={threshold}) - Inline {inline_number}', 
                     fontsize=14, fontweight='bold')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nResults saved to: {output_path}")
    
    # Print statistics
    bsr_pixels = len(crossline_positions)  # Number of crosslines with BSR detection
    total_crosslines = n_traces
    bsr_percentage = (bsr_pixels / total_crosslines) * 100
    
    print(f"\nBSR Detection Statistics:")
    print(f"  Total crosslines: {total_crosslines}")
    print(f"  Crosslines with BSR detected: {bsr_pixels}")
    print(f"  BSR coverage: {bsr_percentage:.2f}%")
    print(f"  Max probability: {np.max(prediction_map):.3f}")
    print(f"  Mean probability: {np.mean(prediction_map):.3f}")
    if len(prob_values) > 0:
        print(f"  Max detected BSR probability: {np.max(prob_values):.3f}")
        print(f"  Mean detected BSR probability: {np.mean(prob_values):.3f}")


def main():
    parser = argparse.ArgumentParser(description='Predict BSR on specific inline')
    parser.add_argument('--inline', type=int, default=88,
                       help='Inline number to process (default: 88)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model (default: auto-detect)')
    parser.add_argument('--seismic_file', type=str, default='blake.sgy',
                       help='Path to seismic file (default: blake.sgy)')
    parser.add_argument('--patch_size', type=int, default=112,
                       help='Patch size (default: 112)')
    parser.add_argument('--stride', type=int, default=56,
                       help='Stride for patch extraction (default: 56)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='BSR detection threshold (default: 0.5)')
    parser.add_argument('--output_dir', type=str, default='./inline_predictions',
                       help='Output directory (default: ./inline_predictions)')
    
    args = parser.parse_args()
    
    # Auto-detect model if not specified
    if args.model_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        best_model = os.path.join(script_dir, 'trained_model', 'best_model.h5')
        final_model = os.path.join(script_dir, 'trained_model', 'final_model.h5')
        
        if os.path.exists(best_model):
            args.model_path = best_model
        elif os.path.exists(final_model):
            args.model_path = final_model
    
    if args.model_path is None or not os.path.exists(args.model_path):
        print("ERROR: Model file not found!")
        return
    
    # Check seismic file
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
    print(f"BSR PREDICTION ON INLINE {args.inline}")
    print("="*70)
    
    # Load model
    print(f"\nLoading model from: {args.model_path}")
    model = keras.models.load_model(args.model_path)
    print("Model loaded successfully")
    
    # Read inline data
    print("\n" + "-"*70)
    inline_data, dt, xline_numbers = read_inline_from_segy(seismic_file, args.inline)
    
    # Standardize
    print("\n" + "-"*70)
    print("Standardizing seismic data...")
    inline_data_std = standardize_seismic(inline_data)
    
    # Extract patches
    print("\n" + "-"*70)
    patches, positions = extract_patches(inline_data_std, args.patch_size, args.stride)
    
    # Predict
    print("\n" + "-"*70)
    predictions = predict_bsr(model, patches)
    
    # Reconstruct map
    print("\n" + "-"*70)
    prediction_map = reconstruct_prediction_map(predictions, positions, 
                                                inline_data.shape, 
                                                args.patch_size, args.stride)
    
    # Plot results
    print("\n" + "-"*70)
    print("Creating visualization...")
    output_path = os.path.join(args.output_dir, f'inline_{args.inline}_bsr_prediction.png')
    plot_inline_with_bsr(inline_data, prediction_map, dt, args.inline, 
                        output_path, args.threshold)
    
    # Save prediction data
    output_data_path = os.path.join(args.output_dir, f'inline_{args.inline}_predictions.npz')
    np.savez(output_data_path,
             seismic_data=inline_data,
             prediction_map=prediction_map,
             dt=dt,
             inline_number=args.inline)
    print(f"Prediction data saved to: {output_data_path}")
    
    print("\n" + "="*70)
    print("BSR PREDICTION COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()
