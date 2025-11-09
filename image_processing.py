import cv2
import os

def resize_image(input_path, output_path, size):
    """
    Resize an image to the specified size and save it to the output path.

    Parameters:
    - input_path: str, path to the input image file.
    - output_path: str, path to save the resized image.
    - size: tuple, desired size (width, height) for the resized image.
    """

    image = cv2.imread(input_path)
    
    if image is None:
        raise ValueError(f"Could not read the image from {input_path}")
    
    resized_image = cv2.resize(image, size)
    cv2.imwrite(output_path, resized_image)

def process_dataset(src_dir, dest_dir, size):
    """
    Recursively process all images in the source directory and its subdirectories,
    preserving the directory structure in the destination directory.
    Used for generating training and testing datasets.

    Parameters:
    - src_dir: str, path to the source directory containing images.
    - dest_dir: str, path to the destination directory to save processed images.
    - size: tuple, desired size (width, height) for the output image resolution.
    """

    if not os.path.exists(src_dir):
        raise ValueError(f"Source directory {src_dir} does not exist.")

    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    # Process all items in the directory
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dest_path = os.path.join(dest_dir, item)

        if os.path.isdir(src_path):
            process_dataset(src_path, dest_path, size) # Recursively process subdirectories
        elif item.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            resize_image(src_path, dest_path, size)

if __name__ == "__main__":
    src_dir = os.path.join("data", "raw_dataset")
    dest_dir = os.path.join("data", "processed_dataset")
    output_size = (320, 240) # width, height

    process_dataset(src_dir, dest_dir, output_size)