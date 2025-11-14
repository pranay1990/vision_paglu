import pydicom
from PIL import Image
import numpy as np


def apply_windowing(image, window_center, window_width):
    """Apply DICOM windowing to improve contrast."""
    min_value = window_center - (window_width / 2)
    max_value = window_center + (window_width / 2)

    # Clip and normalize image
    windowed_image = np.clip(image, min_value, max_value)
    windowed_image = (windowed_image - min_value) / (max_value - min_value) * 255
    return windowed_image.astype(np.uint8)    


# Load DICOM images and apply skull stripping
def load_dicom_images(dicom_files):
    """Loads DICOM images from a folder, and stacks into a list."""
    dicoms = []
    for i in range(len(dicom_files)):
        f = dicom_files[i]
        dcm = pydicom.dcmread(f)
        if hasattr(dcm, 'ImagePositionPatient'):
            dicoms.append((dcm, dcm.ImagePositionPatient[2]))  # Sort by z position
        else:
            dicoms.append((dcm, 0))  # Fallback if no position info

    dicoms.sort(key=lambda x: x[1])
    dicoms = [d[0] for d in dicoms]

    # Extract spacing
    x_spacing, y_spacing = map(float, dicoms[0].PixelSpacing)
    if len(dicoms) > 1:
        z_positions = [d.ImagePositionPatient[2] for d in dicoms]
        z_spacing = np.abs(z_positions[1] - z_positions[0])
    else:
        z_spacing = float(getattr(dicoms[0], 'SliceThickness', 1.0))

    height, width = dicoms[0].pixel_array.shape
    depth = len(dicoms)

    slices_imgs = []

    # Applying windowing
    window_center = 40
    window_width = 80
    for i, dcm in enumerate(dicoms):
        slice_img = dcm.pixel_array.astype(np.float32)
        slice_img = slice_img * dcm.RescaleSlope + dcm.RescaleIntercept
        slice_img = apply_windowing(slice_img, window_center, window_width)
        slices_imgs.append(Image.fromarray(slice_img).convert("RGB"))

    return slices_imgs, (x_spacing, y_spacing, z_spacing)
