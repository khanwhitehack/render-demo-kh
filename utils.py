import cv2
import numpy as np
import pydicom
import os

def preprocess_image(image_path, target_height=224, target_width=224):
    """
    Reads an image from the given path, preprocesses it for the CNN model.
    Handles both DICOM (.dcm) and standard image formats.

    Args:
        image_path (str): Path to the image file.
        target_height (int): Desired height for the image.
        target_width (int): Desired width for the image.

    Returns:
        np.ndarray: Preprocessed image as a 4D numpy array (1, height, width, 1),
                    normalized to 0-1 range, or None if an error occurs.
    """
    img_gray = None
    try:
        # Handle DICOM images
        if image_path.lower().endswith('.dcm'):
            ds = pydicom.dcmread(image_path)
            img_original = ds.pixel_array
            # Normalize DICOM pixel array to 0-255 if necessary
            if img_original.dtype != np.uint8:
                # Use min-max normalization if pixel data is not already 0-255
                img_original = cv2.normalize(img_original, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            img_gray = img_original # DICOMs are often grayscale, if not, further processing is needed

        # Handle standard image formats (PNG, JPG, JPEG)
        else:
            img_gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img_gray is None:
            print(f"Error: Could not read image from {image_path}")
            return None

        # Resize image
        img_resized = cv2.resize(img_gray, (target_width, target_height))

        # Normalize to 0-1 range
        img_norm = img_resized / 255.0

        # Reshape to (1, height, width, channels) for CNN input (1 channel for grayscale)
        img_cnn_input = img_norm.reshape(1, target_height, target_width, 1)

        return img_cnn_input

    except Exception as e:
        print(f"Error during image preprocessing for {image_path}: {e}")
        return None
