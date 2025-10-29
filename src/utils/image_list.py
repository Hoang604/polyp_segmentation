import os


def save_image_names(image_dir='data/raw/images', output_file='data/raw/name.txt'):
    """
    Scans a directory for image files and saves their names to a text file.

    Args:
        image_dir (str): The path to the directory containing the images.
        output_file (str): The path to the text file where the image names will be saved.
    """
    try:
        image_files = [f for f in os.listdir(
            image_dir) if os.path.isfile(os.path.join(image_dir, f))]
        with open(output_file, 'w') as f:
            for name in image_files:
                f.write(f"{name}\n")
        print(f"Image names saved to {output_file}")
    except FileNotFoundError:
        print(f"Error: The directory '{image_dir}' was not found.")
    except Exception as e:
        print(f"An error occurred: {e}")


def get_image_names(path='data/raw/name.txt'):
    """
    Retrieves a list of image names from a text file or a directory.

    Args:
        path (str): The path to the text file or directory containing the image names.

    Returns:
        list: A list of image names, or an empty list if the path cannot be read.
    """
    try:
        if os.path.isfile(path):
            with open(path, 'r') as f:
                image_names = [line.strip() for line in f]
            return image_names
        elif os.path.isdir(path):
            image_names = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
            return image_names
        else:
            print(f"Error: The path '{path}' is not a valid file or directory.")
            return []
    except Exception as e:
        print(f"An error occurred: {e}")
        return []
