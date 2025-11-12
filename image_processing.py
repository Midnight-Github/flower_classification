import cv2
import os

def resizeImage(input_path, output_path, size):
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

def processDataset(src_dir, dest_dir, size, skip_existing=True, failed_files=None):
    """
    Recursively process all images in the source directory and its subdirectories,
    preserving the directory structure in the destination directory.
    Used for generating training and testing datasets.

    Parameters:
    - src_dir: str, path to the source directory containing images.
    - dest_dir: str, path to the destination directory to save processed images.
    - size: tuple, desired size (width, height) for the output image resolution.
    - skip_existing: bool, if True, skip files that already exist in the destination
      (default: True). If False, existing files will be overwritten.
    """

    if failed_files is None:
        failed_files = []

    if not os.path.exists(src_dir):
        raise ValueError(f"Source directory {src_dir} does not exist.")

    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    # Process all items in the directory
    for item in os.listdir(src_dir):
        src_path = os.path.join(src_dir, item)
        dest_path = os.path.join(dest_dir, item)

        if os.path.isdir(src_path):
            # Recursively process subdirectories
            processDataset(src_path, dest_path, size, skip_existing=skip_existing, failed_files=failed_files)
        elif item.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            if skip_existing and os.path.exists(dest_path):
                print(f"Skipping existing file: {dest_path}")
                continue

            print(f"Processing image: {src_path} -> {dest_path}")
            try:
                resizeImage(src_path, dest_path, size)
            except Exception as e:
                print(f"Failed to process: {src_path} - Error: {str(e)}")
                failed_files.append((src_path, str(e)))
    
    return failed_files

if __name__ == "__main__":
    src_dir = os.path.join("data", "raw_dataset")
    dest_dir = os.path.join("data", "processed_dataset")
    output_size = (320, 240) # width, height

    failed_files = processDataset(src_dir, dest_dir, output_size)
    
    # Print summary at the end
    print("\n" + "="*60)
    if failed_files:
        print(f"Processing completed with {len(failed_files)} failed file(s):")
        for src_path, error in failed_files:
            print(f"  - {src_path}")
            print(f"    Error: {error}")
    else:
        print("All files processed successfully!")
    print("="*60)