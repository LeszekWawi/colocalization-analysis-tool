# Colocalization Analysis Tool 🔬

A web-based application for analyzing fluorophore colocalization in microscopy images using Streamlit.

## Features

- **Single Image Analysis**: Upload and analyze individual microscopy images
- **Batch Processing**: Process multiple images simultaneously 
- **ROI Selection**: Define regions of interest for targeted analysis
- **Processing Options**: Background correction, normalization, and Otsu thresholding
- **Real-time Visualization**: View GFP, Cherry channels and colocalization overlay
- **Export Results**: Download analysis results as CSV files

## Metrics Calculated

- **Pearson Correlation Coefficient**: Measures linear correlation between channels
- **GFP Colocalization %**: Percentage of GFP pixels that colocalize with Cherry
- **Cherry Colocalization %**: Percentage of Cherry pixels that colocalize with GFP

## Usage

1. Upload your fluorescence microscopy images (JPG, PNG, TIFF)
2. Adjust processing options in the sidebar:
   - Background Correction: Subtract background noise
   - Normalization: Normalize image intensities
   - Otsu Thresholding: Automatic threshold detection
3. For single images, define Region of Interest using sliders
4. Click "Analyze" to get colocalization metrics
5. For batch processing, upload multiple files and process together
6. Download results as CSV for further analysis

## Installation & Local Testing

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app locally
streamlit run colloc_streamlit_app.py
```

## Deployment

This app can be deployed on Streamlit Cloud for free. See deployment instructions below.

## File Formats Supported

- JPG/JPEG
- PNG  
- TIFF

## Requirements

- Python 3.8+
- OpenCV
- NumPy
- Pandas
- SciPy
- Pillow
- Streamlit
