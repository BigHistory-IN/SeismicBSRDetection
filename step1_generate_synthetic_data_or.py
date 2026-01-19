#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1: Generate Synthetic Training Data for BSR Detection

This script creates synthetic seismic patches that mimic BSR (Bottom Simulating Reflector)
characteristics. BSRs have a distinctive negative-positive polarity pattern.

The synthetic data includes:
- BSR_positive: Real BSR-like (negative then positive)
- BSR_negative: Seabed-like (positive then negative)
- Seabed: Seabed reflections
- Environmental: Background noise and reflections
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import os
import sys
import pickle
import time

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(parent_dir, 'libs'))

try:
    from libs import helper
except ImportError:
    print("Warning: Could not import helper module")
    helper = None

# Import augmentation library
try:
    import albumentations as A
except Exception as e:
    print("Error importing albumentations:", e)
    print("Please install albumentations: `pip install albumentations`")
    sys.exit(1)


# Helper functions (in case helper module is not available)
def one_hot_encode(list_of_labels, num_classes=2):
    """One-hot encode labels"""
    from sklearn.preprocessing import OneHotEncoder
    encoder = OneHotEncoder(categories=[range(num_classes)])
    input_list_of_labels = np.array(list_of_labels).reshape(-1, 1)
    one_hot_encoded_targets = encoder.fit_transform(input_list_of_labels)
    return one_hot_encoded_targets.toarray()


def standardize_seismic(source_data, method="Keep Polarity", feature_range=(-1, 1), SourceData_Bound=None):
    """Standardize seismic data"""
    seismic_data = source_data.copy()
    if SourceData_Bound is not None:
        min_value, max_value = SourceData_Bound
        seismic_data[seismic_data > max_value] = max_value
        seismic_data[seismic_data < min_value] = min_value
    else:
        # Calculate percentile-based bounds
        delta = 1 - 0.99
        lower, upper = np.percentile(seismic_data, [100*delta*0.5, 100*(1-delta*0.5)])
        filtered_data = seismic_data[(seismic_data >= lower) & (seismic_data <= upper)]
        min_value = filtered_data.min()
        max_value = filtered_data.max()
        # Zero centralization
        if np.abs(max_value) > np.abs(min_value) and min_value * max_value < 0:
            min_value = -max_value
        if np.abs(max_value) < np.abs(min_value) and min_value * max_value < 0:
            max_value = -min_value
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


def rotate_image(img, angle):
    """Rotate image by given angle"""
    height, width = img.shape[0], img.shape[1]
    
    if angle % 180 == 0:
        scale = 1
    elif angle % 90 == 0:
        scale = float(max(height, width)) / min(height, width)
    else:
        scale = np.sqrt(np.power(height, 2) + np.power(width, 2)) / np.min([height, width])
    
    rotateMat = cv2.getRotationMatrix2D((width/2, height/2), angle, scale)
    rotateImg = cv2.warpAffine(img, rotateMat, (width, height))
    return rotateImg


def create_background(patch_height, target_thickness_range=None, 
                     target_positive_value_range=[0.2, 0.99], 
                     background_type="zero", rotate_angle_range=[-30, 30]):
    """Create background for synthetic patches"""
    
    def indices_to_split(patch_height):
        lithofacies_list = []
        num_lines = 0
        while num_lines < patch_height:
            facies_thickness = np.rint(np.random.uniform(1, target_thickness_range[0]))
            num_lines += facies_thickness
            if num_lines < patch_height:
                lithofacies_list.append(int(num_lines))
        return lithofacies_list
    
    if background_type == "zero":
        background_patch = np.zeros([patch_height, patch_height])
    elif background_type == "environmental":
        target_height = np.copy(patch_height)
        if rotate_angle_range is not None:
            patch_height = int(np.ceil(1.414 * patch_height))
        depth_index = np.arange(patch_height)
        indices = indices_to_split(patch_height)
        facies_array = np.array_split(depth_index, indices)
        background_patch = np.zeros([patch_height, patch_height])
        background_patch[:facies_array[0][0]] = np.random.uniform(
            -target_positive_value_range[0]*1.5, target_positive_value_range[0]*1.2)
        for facies in facies_array:
            background_patch[facies[0]-1:facies[-1]] = np.random.uniform(
                -target_positive_value_range[0]*1.5, target_positive_value_range[0]*1.2)
        background_patch[-1] = np.random.uniform(
            -target_positive_value_range[0]*1.5, target_positive_value_range[0]*1.5)
        if rotate_angle_range is not None:
            patch_rotated = rotate_image(background_patch, 
                                        np.random.uniform(rotate_angle_range[0], rotate_angle_range[1]))
            background_patch = patch_rotated[
                int((patch_height-target_height)/2):int((patch_height+target_height)/2),
                int((patch_height-target_height)/2):int((patch_height+target_height)/2)]
    
    return background_patch


def create_seabed(target_height, target_center_position, target_thickness_frac,
                 target_negative_range, target_positive_range, 
                 rotate_angle_range=[-8, 8]):
    """Generate seabed reflection (positive-negative polarity)"""
    big_size = int(np.ceil(1.414 * target_height))
    patch = create_background(big_size, background_type="zero")
    background_big = create_background(big_size, background_type="environmental",
                                      target_thickness_range=[4, 8],
                                      target_positive_value_range=[0.2, 0.99],
                                      rotate_angle_range=rotate_angle_range)
    
    # Seabed reflection
    target_positive = np.random.uniform(target_positive_range[0], target_positive_range[1])
    target_negative = np.random.uniform(target_negative_range[0], target_negative_range[1])
    target_center_ind = int(target_center_position * big_size)
    target_thickness_num = int(target_thickness_frac * big_size)
    patch[target_center_ind-int(target_thickness_num/2):target_center_ind] = target_positive
    patch[target_center_ind:target_center_ind+int(target_thickness_num/2)] = target_negative
    patch[target_center_ind+int(target_thickness_num/2):] = \
        background_big[target_center_ind+int(target_thickness_num/2):]
    patch_rotated = rotate_image(patch, np.random.uniform(rotate_angle_range[0], rotate_angle_range[1]))
    
    target_patch = patch_rotated[int((big_size-target_height)/2):int((big_size+target_height)/2),
                                int((big_size-target_height)/2):int((big_size+target_height)/2)]
    label = 0  # Non-BSR
    return target_patch, label


def create_bsr_like(target_height, target_center_position, target_thickness_frac,
                   target_negative_range, target_positive_range,
                   bsr_type="BSR_positive", rotate_angle_range=[-15, 15]):
    """
    Generate BSR-like reflection
    BSR_positive: real BSR (negative-positive polarity)
    BSR_negative: seabed-like (positive-negative polarity)
    """
    big_size = int(np.ceil(1.414 * target_height))
    
    # Background reflection
    background_big = create_background(big_size, background_type="environmental",
                                      target_thickness_range=[4, 8],
                                      target_positive_value_range=[0.2, 0.99],
                                      rotate_angle_range=[-20, 20])
    
    # Target reflection
    patch = np.zeros([big_size, big_size])
    target_positive = np.random.uniform(target_positive_range[0], target_positive_range[1])
    target_negative = np.random.uniform(target_negative_range[0], target_negative_range[1])
    target_center_ind = int(target_center_position * big_size)
    target_thickness_num = int(target_thickness_frac * big_size)
    
    if bsr_type == "BSR_positive":
        # BSR: negative then positive (characteristic of BSR)
        patch[target_center_ind-int(target_thickness_num/2):target_center_ind] = target_negative
        patch[target_center_ind:target_center_ind+int(target_thickness_num/2)] = target_positive
        label = 1  # BSR
    elif bsr_type == "BSR_negative":
        # Seabed-like: positive then negative
        patch[target_center_ind-int(target_thickness_num/2):target_center_ind] = target_positive
        patch[target_center_ind:target_center_ind+int(target_thickness_num/2)] = target_negative
        label = 0  # Non-BSR
    
    patch_rotated = rotate_image(patch, np.random.uniform(rotate_angle_range[0], rotate_angle_range[1]))
    
    # Merge patch
    patch_rotated = np.where(patch_rotated == 0, background_big, patch_rotated)
    target_patch = patch_rotated[int((big_size-target_height)/2):int((big_size+target_height)/2),
                                int((big_size-target_height)/2):int((big_size+target_height)/2)]
    
    return target_patch, label


def generate_patches(num_samples, patch_type="BSR_positive", patch_size=112):
    """Generate patches of specified type"""
    num_samples = int(np.round(num_samples))
    target_center_position = np.random.normal(0.5, 0.05, num_samples)
    target_thickness = np.random.uniform(0.06, 0.1, num_samples)
    
    target_positive_value_range = np.array([0.2, 0.99])
    target_negative_value_range = -target_positive_value_range
    
    patch_list = []
    label_list = []
    print(f"\nGenerating {patch_type} patches...")
    
    if patch_type == "BSR_positive":
        for i in tqdm(range(num_samples)):
            patch, label = create_bsr_like(patch_size, target_center_position[i],
                                          target_thickness[i], target_negative_value_range,
                                          target_positive_value_range, bsr_type="BSR_positive")
            label_list.append(label)
            patch_list.append(patch)
    
    elif patch_type == "BSR_negative":
        for i in tqdm(range(num_samples)):
            patch, label = create_bsr_like(patch_size, target_center_position[i],
                                          target_thickness[i], target_negative_value_range,
                                          target_positive_value_range, bsr_type="BSR_negative")
            label_list.append(label)
            patch_list.append(patch)
    
    elif patch_type == "seabed":
        for i in tqdm(range(num_samples)):
            patch, label = create_seabed(patch_size, target_center_position[i],
                                        target_thickness[i], target_negative_value_range,
                                        target_positive_value_range)
            label_list.append(label)
            patch_list.append(patch)
    
    elif patch_type == "environmental":
        for i in tqdm(range(num_samples)):
            patch = create_background(patch_size, background_type="environmental",
                                     target_thickness_range=[4, 8],
                                     target_positive_value_range=[0.2, 0.99],
                                     rotate_angle_range=[-20, 20])
            label = 0
            label_list.append(label)
            patch_list.append(patch)
    
    return patch_list, label_list


def make_samples(patches_list, labels_list, corrupt_guidance, num_classes=2,
                shuffle=True, seismic_standardize=True):
    """Apply augmentation and create training samples"""
    
    samples_list = []
    label_list = []
    label_note_list = []
    
    for i in range(len(patches_list)):
        samples_list.extend(patches_list[i])
        label_list.extend(labels_list[i])
    
    num_patch = len(samples_list)
    patch_size = samples_list[0].shape[0]
    patches_tensor = np.zeros((num_patch, patch_size, patch_size))
    labels_tensor = np.zeros((num_patch, num_classes))
    
    print("\nProcessing samples with augmentation...")
    for i in tqdm(range(num_patch)):
        temp_array = samples_list[i]
        # Brightness variation
        temp_array = temp_array * np.random.uniform(low=0.2, high=1)
        label_note = "Bright; "
        
        # Apply augmentations
        for aug in corrupt_guidance:
            if aug[0] >= np.random.random():
                res = aug[-1](image=np.float32(temp_array))
                temp_array = res["image"]
                label_note += aug[1] + "; "
        
        patches_tensor[i, :] = temp_array
        labels_tensor[i, :] = one_hot_encode(label_list[i], num_classes=num_classes)
        label_note_list.append(label_note)
    
    # Seismic standardization
    if seismic_standardize:
        patches_tensor = standardize_seismic(patches_tensor, method="Keep Polarity",
                                            feature_range=(-1, 1), SourceData_Bound=None)
    
    # Shuffle
    if shuffle:
        state = np.random.get_state()
        np.random.shuffle(patches_tensor)
        np.random.set_state(state)
        np.random.shuffle(labels_tensor)
        np.random.set_state(state)
        np.random.shuffle(label_note_list)
    
    return patches_tensor, labels_tensor, label_note_list


def generate_and_save_samples(num_samples, patch_height, samples_category,
                              tag_type_list, corrupt_list, samples_save_dir):
    """Main function to generate and save training/test samples"""
    
    patches_list = []
    labels_list = []
    
    # Generate patches for each category
    for tag_type in tag_type_list:
        patch_list, patch_labels = generate_patches(
            int(num_samples * tag_type[0]), patch_type=tag_type[1], patch_size=patch_height)
        patches_list.append(patch_list)
        labels_list.append(patch_labels)
    
    # Make samples with augmentation
    print(f"\nProcessing {num_samples} samples, patch size: {patch_height} for {samples_category}")
    patches_tensor, labels_tensor, label_note_list = make_samples(
        patches_list, labels_list, corrupt_list, shuffle=True, seismic_standardize=True)
    
    # Resize patches from 48x48 to 112x112 for model input
    target_size = 112
    if patch_height != target_size:
        print(f"Resizing patches from {patch_height}x{patch_height} to {target_size}x{target_size}...")
        resized_patches = np.zeros((patches_tensor.shape[0], target_size, target_size))
        for i in range(patches_tensor.shape[0]):
            resized_patches[i] = Square_Sampling(patches_tensor[i], square_size=target_size)
        patches_tensor = resized_patches
        tensor_size = target_size
    else:
        tensor_size = patch_height
    
    # Reshape to tensor format
    learning_tensor = patches_tensor.reshape(-1, tensor_size, tensor_size, 1)
    
    # Save samples
    print("\nSaving samples...")
    os.makedirs(samples_save_dir, exist_ok=True)
    
    filename = f"Patches_samples_n{num_samples}s{patch_height}_{time.strftime('%Y%m%d%H%M')}_{samples_category}.pkl"
    filepath = os.path.join(samples_save_dir, filename)
    
    with open(filepath, 'wb') as f:
        pickle.dump((learning_tensor, labels_tensor, label_note_list), f, protocol=4)
    
    print(f"Samples saved to: {filepath}")
    
    # Save note file
    note_file = os.path.join(samples_save_dir,
                            f"Note_samples_n{num_samples}s{patch_height}_{time.strftime('%Y%m%d%H%M')}_{samples_category}.txt")
    with open(note_file, "w") as log:
        log.write(f"{time.strftime('%Y%m%d%H%M')} note for samples\n\n")
        log.write("Tag type:\n")
        for tag_type in tag_type_list:
            log.write(f" {tag_type[1]}: {tag_type[0]}\n")
        log.write(f"\nNumber of samples: {num_samples}; patch height (size): {patch_height}\n\n")
        log.write("\nCorrupt/Augmentation info.:\n\n")
        for aug in corrupt_list:
            log.write(f" {str(aug)}\n\n")
    
    return filepath


if __name__ == "__main__":
    
    # ========================================================================
    #                         Configuration
    # ========================================================================
    
    # Patch settings
    patch_height = 48  # Initial patch size (will be resampled to 112x112 for training)
    
    # Training data
    num_train_samples = 5000  # Increase for better training
    
    # Test data
    num_test_samples = 1000
    
    # Output directory
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "synthetic_data")
    
    # Tag types (proportion, type)
    tag_type_list = [
        [0.5, "BSR_positive"],     # Real BSR (negative-positive)
        [0.38, "BSR_negative"],    # Seabed-like
        [0.02, "seabed"],          # Seabed
        [0.1, "environmental"],    # Background
    ]
    
    # Augmentation for training data
    corrupt_list_train = [
        [0.4, "Blur", A.GaussianBlur(blur_limit=(3, 7), sigma_limit=(0.05, 2), p=1)],
        [0.5, "Gau.Noise", A.GaussNoise(var_limit=(0.001, 0.05), p=1)],
        [0.35, "Elas.Trans.", A.ElasticTransform(alpha=2.0, sigma=1.0, alpha_affine=1.0, p=1)],
        [0.4, "Sharpen", A.Sharpen(alpha=(0.05, 0.5), lightness=(0.75, 1.25), p=1)],
        [0.35, "Persp.Tras.", A.Perspective(scale=(0.01, 0.1), p=1)],
        [0.35, "Cors.Drop.", A.CoarseDropout(
            max_holes=15,
            max_height=int(patch_height*0.25),
            max_width=int(patch_height*0.25),
            min_holes=1,
            min_height=int(patch_height*0.05),
            min_width=int(patch_height*0.05),
            p=1)]
    ]
    
    # Augmentation for test data
    corrupt_list_test = [
        [0.5, "Blur", A.GaussianBlur(blur_limit=(3, 9), sigma_limit=(0.05, 3), p=1)],
        [0.5, "Gau.Noise", A.GaussNoise(var_limit=(0.001, 0.15), p=1)],
        [0.45, "Elas.Trans.", A.ElasticTransform(alpha=3.0, sigma=2.0, alpha_affine=1.0, p=1)],
        [0.5, "Sharpen", A.Sharpen(alpha=(0.05, 0.7), lightness=(0.7, 1.3), p=1)],
        [0.45, "Persp.Tras.", A.Perspective(scale=(0.01, 0.2), p=1)],
        [0.4, "Cors.Drop.", A.CoarseDropout(
            max_holes=20,
            max_height=int(patch_height*0.3),
            max_width=int(patch_height*0.3),
            min_holes=1,
            min_height=int(patch_height*0.05),
            min_width=int(patch_height*0.05),
            p=1)]
    ]
    
    # ========================================================================
    #                    Generate Training Data
    # ========================================================================
    
    print("\n" + "="*70)
    print("GENERATING TRAINING DATA")
    print("="*70)
    
    train_file = generate_and_save_samples(
        num_train_samples, patch_height, "Train",
        tag_type_list, corrupt_list_train, output_dir
    )
    
    # ========================================================================
    #                    Generate Test Data
    # ========================================================================
    
    print("\n" + "="*70)
    print("GENERATING TEST DATA")
    print("="*70)
    
    test_file = generate_and_save_samples(
        num_test_samples, patch_height, "Test",
        tag_type_list, corrupt_list_test, output_dir
    )
    
    print("\n" + "="*70)
    print("SYNTHETIC DATA GENERATION COMPLETE")
    print("="*70)
    print(f"\nTraining data: {train_file}")
    print(f"Test data: {test_file}")
    print(f"\nNext step: Run step2_train_model.py to train the BSR detector")
