# -*- coding: utf-8 -*-
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from PIL import Image
import io
import zipfile
import tempfile
import os

# Configure page
st.set_page_config(
    page_title="Colocalization Analysis Tool",
    page_icon="🔬",
    layout="wide"
)

# Initialize session state variables
if 'roi_coordinates' not in st.session_state:
    st.session_state.roi_coordinates = None
if 'current_image' not in st.session_state:
    st.session_state.current_image = None
if 'gfp_channel' not in st.session_state:
    st.session_state.gfp_channel = None
if 'cherry_channel' not in st.session_state:
    st.session_state.cherry_channel = None

def otsu_threshold(image):
    """Apply Otsu's automatic thresholding to find optimal threshold."""
    if image.dtype != np.uint8:
        image_uint8 = ((image - np.min(image)) / (np.max(image) - np.min(image)) * 255).astype(np.uint8)
    else:
        image_uint8 = image
    
    threshold_value, binary_image = cv2.threshold(image_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary_image, threshold_value

def subtract_background(image, threshold=20):
    """Subtract background from image."""
    background = np.mean(image[image < threshold])
    return np.maximum(image - background, 0)

def normalize_image(image):
    """Normalize image to 0-255 range."""
    return (image - np.min(image)) / (np.max(image) - np.min(image)) * 255

def load_image_channels(uploaded_file):
    """Load image and extract GFP and Cherry channels."""
    image = Image.open(uploaded_file)
    image_array = np.array(image.convert('RGB'))
    
    # Extract channels: GFP (green), Cherry (red)
    gfp = image_array[:, :, 1]  # Green channel
    cherry = image_array[:, :, 0]  # Red channel
    
    return gfp, cherry, image_array

def apply_processing(image, subtract_bg=False, normalize=False):
    """Apply selected processing options to image."""
    processed = image.copy()
    if subtract_bg:
        processed = subtract_background(processed)
    if normalize:
        processed = normalize_image(processed)
    return processed.astype(np.uint8)

def create_colocalization_overlay(gfp_channel, cherry_channel, use_otsu=False, threshold=50):
    """Create overlay showing colocalized pixels."""
    if use_otsu:
        gfp_binary, _ = otsu_threshold(gfp_channel)
        cherry_binary, _ = otsu_threshold(cherry_channel)
        gfp_mask = gfp_binary > 0
        cherry_mask = cherry_binary > 0
    else:
        gfp_mask = gfp_channel > threshold
        cherry_mask = cherry_channel > threshold
    
    # Find colocalized pixels
    colocalized_mask = gfp_mask & cherry_mask
    
    # Create overlay image
    overlay = np.zeros((gfp_channel.shape[0], gfp_channel.shape[1], 3), dtype=np.uint8)
    overlay[colocalized_mask] = [255, 255, 255]  # White for colocalized pixels
    
    return overlay, colocalized_mask

def calculate_colocalization_percentage(gfp, cherry, use_otsu=False, threshold=50):
    """Calculate colocalization percentages."""
    if use_otsu:
        gfp_binary, _ = otsu_threshold(gfp)
        cherry_binary, _ = otsu_threshold(cherry)
        gfp_mask = gfp_binary > 0
        cherry_mask = cherry_binary > 0
    else:
        gfp_mask = gfp > threshold
        cherry_mask = cherry > threshold
    
    colocalized_mask = gfp_mask & cherry_mask
    
    total_gfp_pixels = np.sum(gfp_mask)
    total_cherry_pixels = np.sum(cherry_mask)
    colocalized_pixels = np.sum(colocalized_mask)
    
    gfp_colloc_percentage = (colocalized_pixels / total_gfp_pixels * 100) if total_gfp_pixels > 0 else 0
    cherry_colloc_percentage = (colocalized_pixels / total_cherry_pixels * 100) if total_cherry_pixels > 0 else 0
    
    return gfp_colloc_percentage, cherry_colloc_percentage

def calculate_pearson(gfp, cherry):
    """Calculate Pearson correlation coefficient."""
    gfp_flat = gfp.flatten()
    cherry_flat = cherry.flatten()
    return pearsonr(gfp_flat, cherry_flat)[0]

def process_single_image(gfp, cherry, roi_coords=None, subtract_bg=False, normalize=False, use_otsu=False):
    """Process a single image and return analysis results."""
    # Apply ROI if specified
    if roi_coords:
        x1, y1, x2, y2 = roi_coords
        gfp_roi = gfp[y1:y2, x1:x2]
        cherry_roi = cherry[y1:y2, x1:x2]
    else:
        gfp_roi = gfp
        cherry_roi = cherry
    
    # Apply processing
    gfp_processed = apply_processing(gfp_roi, subtract_bg, normalize)
    cherry_processed = apply_processing(cherry_roi, subtract_bg, normalize)
    
    # Calculate metrics
    pearson = calculate_pearson(gfp_processed, cherry_processed)
    gfp_coloc, cherry_coloc = calculate_colocalization_percentage(
        gfp_processed, cherry_processed, use_otsu
    )
    
    return pearson, gfp_coloc, cherry_coloc

# Streamlit App Layout
st.title("🔬 Colocalization Analysis Tool")
st.markdown("Analyze fluorophore colocalization in microscopy images")

# Sidebar for processing options
st.sidebar.header("Processing Options")
subtract_bg = st.sidebar.checkbox("Background Correction")
normalize = st.sidebar.checkbox("Normalization")
use_otsu = st.sidebar.checkbox("Otsu Thresholding")

if not use_otsu:
    threshold = st.sidebar.slider("Threshold Value", 0, 255, 50)
else:
    threshold = 50  # Default, won't be used

# Main content area
tab1, tab2 = st.tabs(["Single Image Analysis", "Batch Processing"])

with tab1:
    st.header("Single Image Analysis")
    
    uploaded_file = st.file_uploader("Choose an image file", type=['jpg', 'jpeg', 'png', 'tiff'])
    
    if uploaded_file is not None:
        # Load image
        gfp, cherry, original_image = load_image_channels(uploaded_file)
        st.session_state.gfp_channel = gfp
        st.session_state.cherry_channel = cherry
        st.session_state.current_image = original_image
        
        # Display original image
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Image")
            st.image(original_image, use_column_width=True)
        
        with col2:
            st.subheader("ROI Selection")
            st.info("Use the sliders below to define Region of Interest (ROI)")
            
            # ROI controls
            img_height, img_width = original_image.shape[:2]
            
            x1 = st.slider("X1 (left)", 0, img_width-1, 0)
            x2 = st.slider("X2 (right)", 0, img_width-1, img_width-1)
            y1 = st.slider("Y1 (top)", 0, img_height-1, 0)
            y2 = st.slider("Y2 (bottom)", 0, img_height-1, img_height-1)
            
            # Ensure valid coordinates
            if x2 <= x1:
                x2 = x1 + 1
            if y2 <= y1:
                y2 = y1 + 1
                
            roi_coords = (x1, y1, x2, y2)
            st.session_state.roi_coordinates = roi_coords
        
        # Process image and show results
        if st.button("Analyze Image", type="primary"):
            pearson, gfp_coloc, cherry_coloc = process_single_image(
                gfp, cherry, roi_coords, subtract_bg, normalize, use_otsu
            )
            
            # Display results
            st.subheader("Analysis Results")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Pearson Correlation", f"{pearson:.3f}")
            with col2:
                st.metric("GFP Colocalization %", f"{gfp_coloc:.1f}%")
            with col3:
                st.metric("Cherry Colocalization %", f"{cherry_coloc:.1f}%")
            
            # Show channel analysis
            st.subheader("Channel Analysis")
            
            # Apply ROI and processing
            gfp_roi = gfp[y1:y2, x1:x2]
            cherry_roi = cherry[y1:y2, x1:x2]
            gfp_processed = apply_processing(gfp_roi, subtract_bg, normalize)
            cherry_processed = apply_processing(cherry_roi, subtract_bg, normalize)
            
            # Create overlay
            overlay, _ = create_colocalization_overlay(gfp_processed, cherry_processed, use_otsu, threshold)
            
            # Display channels
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("GFP Channel")
                gfp_display = np.zeros((gfp_processed.shape[0], gfp_processed.shape[1], 3), dtype=np.uint8)
                gfp_display[:, :, 1] = gfp_processed
                st.image(gfp_display, use_column_width=True)
            
            with col2:
                st.subheader("Cherry Channel")
                cherry_display = np.zeros((cherry_processed.shape[0], cherry_processed.shape[1], 3), dtype=np.uint8)
                cherry_display[:, :, 0] = cherry_processed
                st.image(cherry_display, use_column_width=True)
            
            with col3:
                st.subheader("Colocalized Pixels")
                st.image(overlay, use_column_width=True)

with tab2:
    st.header("Batch Processing")
    st.info("Upload multiple images for batch analysis")
    
    uploaded_files = st.file_uploader(
        "Choose multiple image files", 
        type=['jpg', 'jpeg', 'png', 'tiff'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.write(f"Uploaded {len(uploaded_files)} files")
        
        if st.button("Process All Images", type="primary"):
            results = []
            progress_bar = st.progress(0)
            
            for i, uploaded_file in enumerate(uploaded_files):
                try:
                    gfp, cherry, _ = load_image_channels(uploaded_file)
                    pearson, gfp_coloc, cherry_coloc = process_single_image(
                        gfp, cherry, None, subtract_bg, normalize, use_otsu
                    )
                    
                    results.append({
                        "Image": uploaded_file.name,
                        "Pearson Correlation": f"{pearson:.3f}",
                        "GFP Colocalization %": f"{gfp_coloc:.1f}",
                        "Cherry Colocalization %": f"{cherry_coloc:.1f}"
                    })
                    
                except Exception as e:
                    st.error(f"Error processing {uploaded_file.name}: {str(e)}")
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            # Display results
            if results:
                st.subheader("Batch Analysis Results")
                df = pd.DataFrame(results)
                st.dataframe(df, use_container_width=True)
                
                # Calculate averages
                numerical_cols = ["Pearson Correlation", "GFP Colocalization %", "Cherry Colocalization %"]
                averages = {}
                for col in numerical_cols:
                    values = [float(val.rstrip('%')) for val in df[col]]
                    averages[col] = np.mean(values)
                
                st.subheader("Group Averages")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Average Pearson", f"{averages['Pearson Correlation']:.3f}")
                with col2:
                    st.metric("Average GFP Coloc %", f"{averages['GFP Colocalization %']:.1f}%")
                with col3:
                    st.metric("Average Cherry Coloc %", f"{averages['Cherry Colocalization %']:.1f}%")
                
                # Download results as CSV
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download Results as CSV",
                    data=csv,
                    file_name="colocalization_results.csv",
                    mime="text/csv"
                )

# Footer
st.markdown("---")
st.markdown("**Instructions:**")
st.markdown("1. Upload your fluorescence microscopy images")
st.markdown("2. Adjust processing options in the sidebar")
st.markdown("3. For single images, define ROI using sliders")
st.markdown("4. Click 'Analyze' to get colocalization metrics")
st.markdown("5. For batch processing, upload multiple files and process together")