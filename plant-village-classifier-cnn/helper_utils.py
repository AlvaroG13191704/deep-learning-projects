from torch.utils.data import Dataset
from torch.hub import tqdm
import os
import matplotlib.pyplot as plt
import numpy as np
from directory_tree import DisplayTree
from fastai.vision.core import show_image, show_titled_image
from torchvision import transforms
import random
import torch
from collections import defaultdict
import math


class Denormalize:
    def __init__(self, mean, std):
        new_mean = [-m / s for m, s in zip(mean, std)]
        new_std = [1 / s for s in std]

        self.denormalize = transforms.Normalize(mean=new_mean, std=new_std)

    def __call__(self, tensor):
        return self.denormalize(tensor)


class NestedProgressBar:
    """A handler for nested tqdm progress bars for training and evaluation loops.

    This class creates and manages an outer progress bar for epochs and an
    inner progress bar for batches. It supports automatic detection for
    terminal and notebook environments and includes a granularity feature to
    control the number of visual updates for very long processes.
    """

    def __init__(
        self,
        total_epochs,
        total_batches,
        g_epochs=None,
        g_batches=None,
        use_notebook=True,
        epoch_message_freq=None,
        batch_message_freq=None,
        mode="train",
    ):
        """Initializes the nested progress bars.

        Args:
            total_epochs (int): The absolute total number of epochs.
            total_batches (int): The absolute total number of batches per epoch.
            g_epochs (int, optional): The visual granularity for the epoch bar.
                                      Defaults to total_epochs.
            g_batches (int, optional): The visual granularity for the batch bar.
                                       Defaults to total_batches.
            use_notebook (bool, optional): A flag to control notebook mode.
                                           `tqdm.auto` is used, so this is
                                           often not needed. Defaults to True.
            epoch_message_freq (int, optional): Frequency to log epoch
                                                messages. Defaults to None.
            batch_message_freq (int, optional): Frequency to log batch
                                                messages. Defaults to None.
            mode (str, optional): The operational mode, either 'train' or 'eval'.
                                  Defaults to "train".
        """
        # Store initial configuration
        self.mode = mode
        self.use_notebook = use_notebook
        self.epoch_message_freq = epoch_message_freq
        self.batch_message_freq = batch_message_freq

        # Import the appropriate tqdm implementation
        from tqdm.auto import tqdm as tqdm_impl

        self.tqdm_impl = tqdm_impl

        # Store the absolute total counts for epochs and batches
        self.total_epochs_raw = total_epochs
        self.total_batches_raw = total_batches
        # Determine the visual granularity, ensuring it doesn't exceed the total count
        self.g_epochs = min(g_epochs or self.total_epochs_raw, self.total_epochs_raw)
        self.g_batches = min(
            g_batches or self.total_batches_raw, self.total_batches_raw
        )
        # Set the progress bar totals to the calculated granularity
        self.total_epochs = self.g_epochs
        self.total_batches = self.g_batches

        # Initialize the progress bar widgets
        self._init_bars()

    def _init_bars(self):
        """Initializes or re-initializes the progress bar widgets."""
        # Close existing epoch bar if it exists, ignoring any errors
        if hasattr(self, "epoch_bar") and self.epoch_bar is not None:
            try:
                self.epoch_bar.close()
            except Exception:
                pass
        # Close existing batch bar if it exists, ignoring any errors
        if hasattr(self, "batch_bar") and self.batch_bar is not None:
            try:
                self.batch_bar.close()
            except Exception:
                pass

        # Initialize bars for training mode with nested layout
        if self.mode == "train":
            self.epoch_bar = self.tqdm_impl(
                total=self.total_epochs, desc="Current Epoch", position=0, leave=True
            )
            self.batch_bar = self.tqdm_impl(
                total=self.total_batches, desc="Current Batch", position=1, leave=False
            )
        # Initialize a single bar for evaluation mode
        elif self.mode == "eval":
            self.epoch_bar = None
            self.batch_bar = self.tqdm_impl(
                total=self.total_batches, desc="Evaluating", position=0, leave=False
            )

        # Initialize trackers for the last visualized update step
        self.last_epoch_step = -1
        self.last_batch_step = -1

    def update_epoch(self, epoch, postfix_dict=None, message=None):
        """Updates the epoch-level progress bar.

        Args:
            epoch (int): The current epoch number.
            postfix_dict (dict, optional): A dictionary of metrics to display.
                                           Defaults to None.
            message (str, optional): A message to potentially log. Defaults to None.
        """
        # Skip epoch updates if not in training mode
        if self.mode != "train":
            return
        # Map the raw epoch count to its corresponding visual step based on granularity
        epoch_step = math.floor((epoch - 1) * self.g_epochs / self.total_epochs_raw)

        # Update the progress bar only when the visual step changes
        if epoch_step > self.last_epoch_step:
            update_amount = epoch_step - self.last_epoch_step
            self.epoch_bar.update(update_amount)
            self.last_epoch_step = epoch_step
        # Ensure the progress bar completes on the final epoch
        elif epoch == self.total_epochs_raw and self.epoch_bar.n < self.g_epochs:
            self.epoch_bar.update(self.g_epochs - self.epoch_bar.n)
            self.last_epoch_step = epoch_step

        # Set the dynamic description for the progress bar
        self.epoch_bar.set_description(f"Training - Current Epoch: {epoch}")
        # Update the postfix with any provided metrics or information
        if postfix_dict:
            self.epoch_bar.set_postfix(postfix_dict)

        # Reset the inner batch bar at the start of each new epoch
        self.batch_bar.reset()
        self.last_batch_step = -1

    def update_batch(self, batch, postfix_dict=None, message=None):
        """Updates the batch-level progress bar.

        Args:
            batch (int): The current batch number.
            postfix_dict (dict, optional): A dictionary of metrics to display.
                                           Defaults to None.
            message (str, optional): A message to potentially log. Defaults to None.
        """
        # Map the raw batch count to its corresponding visual step
        batch_step = math.floor((batch - 1) * self.g_batches / self.total_batches_raw)

        # Update the progress bar only when the visual step changes
        if batch_step > self.last_batch_step:
            update_amount = batch_step - self.last_batch_step
            self.batch_bar.update(update_amount)
            self.last_batch_step = batch_step
        # Ensure the progress bar completes on the final batch
        elif batch == self.total_batches_raw and self.batch_bar.n < self.g_batches:
            self.batch_bar.update(self.g_batches - self.batch_bar.n)
            self.last_batch_step = batch_step

        # Set the dynamic description for the progress bar based on the mode
        if self.mode == "train":
            self.batch_bar.set_description(f"Training - Current Batch: {batch}")
        elif self.mode == "eval":
            self.batch_bar.set_description(f"Evaluation - Current Batch: {batch}")

        # Update the postfix with any provided metrics
        if postfix_dict:
            self.batch_bar.set_postfix(postfix_dict)

    def maybe_log_epoch(self, epoch, message):
        """Logs a message at a specified epoch frequency.

        Args:
            epoch (int): The current epoch number.
            message (str): The message to log.
        """
        if self.epoch_message_freq and epoch % self.epoch_message_freq == 0:
            print(message)

    def maybe_log_batch(self, batch, message):
        """Logs a message at a specified batch frequency.

        Args:
            batch (int): The current batch number.
            message (str): The message to log.
        """
        if self.batch_message_freq and batch % self.batch_message_freq == 0:
            print(message)

    def close(self, last_message=None):
        """Closes all active progress bars and optionally prints a final message.

        Args:
            last_message (str, optional): A final message to print after closing.
                                          Defaults to None.
        """
        # Print a concluding message if one is provided
        if last_message:
            print(last_message)
        # Ensure the batch bar is closed in evaluation mode
        if self.mode == "eval":
            self.batch_bar.close()

    def reset(self):
        """Resets the progress of the bars without re-creating the widgets."""
        # Reset the epoch bar if it exists
        if self.mode == "train" and self.epoch_bar:
            self.epoch_bar.reset()
        # Reset the batch bar if it exists
        if self.batch_bar:
            self.batch_bar.reset()
        # Reset the step trackers
        self.last_epoch_step = -1
        self.last_batch_step = -1


def set_seed(seed=42):
    """
    Sets the random seed for various libraries to ensure reproducibility.

    Args:
        seed: The integer value to use as the random seed.
    """
    # Set the seed for PyTorch CPU operations
    torch.manual_seed(seed)
    # Set the seed for PyTorch CUDA operations on all GPUs
    torch.mps.manual_seed(seed)
    # Set the seed for NumPy's random number generator
    np.random.seed(seed)
    # Set the seed for Python's built-in random module
    random.seed(seed)
    # Configure CuDNN to use deterministic algorithms
    torch.backends.cudnn.deterministic = True
    # Disable the CuDNN benchmark mode, which can be non-deterministic
    torch.backends.cudnn.benchmark = False


def plot_img(img, label=None, info=None, ax=None):
    def add_info_text(ax, info):
        ax.text(
            0.5, -0.1, info, transform=ax.transAxes, ha="center", va="top", fontsize=10
        )
        ax.xaxis.set_label_position("top")

    # using show_image from fastai to handle different image types
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    if label:
        title = f"Label: {label}"
        show_titled_image((img, title), ax=ax)
    else:
        show_image(img, ax=ax)

    if info:
        # Add info as text below the image
        add_info_text(ax, info)

    if ax is None:
        plt.show()


def get_grid(num_rows, num_cols, figsize=(16, 8)):
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    if num_rows == 1:
        axes = [axes]  # Ensure axes is iterable
    elif num_cols == 1:
        axes = [[ax] for ax in axes]  # Ensure 2D list
    return fig, axes


def print_data_folder_structure(root_dir, max_depth=1):
    """Print the folder structure of the dataset directory."""
    config_tree = {
        "dirPath": root_dir,
        "onlyDirs": False,
        "maxDepth": max_depth,
        "sortBy": 1,  # Sort by type (files first, then folders)
    }
    DisplayTree(**config_tree)


def explore_extensions(root_dir):
    """Explore and print the file extensions in the dataset directory."""
    extensions = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            ext = os.path.splitext(filename)[1].lower()
            if ext not in extensions:
                extensions[ext] = []
            extensions[ext].append(os.path.join(dirpath, filename))
    return extensions


def visual_exploration(dataset, num_rows=2, num_cols=4):
    """Visual exploration of the dataset by displaying random samples in a grid."""
    # Calculate total number of samples to display
    total_samples = num_rows * num_cols

    # Randomly select indices from the dataset without replacement
    # This ensures we get a diverse sample of the dataset
    indices = np.random.choice(len(dataset), total_samples, replace=False)

    # Create a grid of subplots with appropriate figure size
    # Each subplot gets (3 x 4) inches per image for good visibility
    fig, axes = get_grid(num_rows, num_cols, figsize=(num_cols * 3, num_rows * 4))

    # Iterate through each axis and corresponding random index
    for ax, idx in zip(axes.flatten(), indices):
        # Load image and label from dataset at the random index
        image, label = dataset[idx]

        # Get human-readable description for the label
        description = dataset.get_label_description(label)

        # Create a combined label string with both number and description
        label = f"{label} - {description}"

        # Create info string showing index and image dimensions
        info = f"Index: {idx} Size: {image.size}"

        # Plot the image on the current axis with label and info
        plot_img(image, label=label, info=info, ax=ax)

    # Display the complete grid of images
    plt.show()


def visualise_images(loader, grid):
    """
    Visualizes a grid of random images from a dataset, showing one image per class.

    Args:
        loader: The DataLoader object containing the dataset.
        grid: A tuple specifying the grid dimensions as (rows, cols).
    """
    # Unpack the grid dimensions from the input tuple
    rows, cols = grid
    # Calculate the total number of images to display in the grid
    num_images_to_show = rows * cols

    # Get the dataset object from the DataLoader
    dataset_to_show = loader.dataset

    # Create a dictionary to store lists of indices for each class
    class_indices = defaultdict(list)
    # Iterate through the dataset to populate the class_indices dictionary
    for idx, target in enumerate(dataset_to_show.targets):
        class_indices[target].append(idx)

    # Get the list of class names from the dataset
    class_names = dataset_to_show.classes

    # Create a figure and a set of subplots for the grid layout
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))

    # Iterate over each subplot in the grid
    for i, ax in enumerate(axes.flat):
        # If the current index is out of bounds, turn off the subplot axis
        if i >= num_images_to_show or i >= len(class_names):
            ax.axis("off")
            continue

        # Set the class label based on the current iteration index
        class_label = i

        # Get the list of image indices for the current class
        indices_for_class = class_indices[class_label]
        # If there are no images for this class, turn off the subplot axis
        if not indices_for_class:
            ax.axis("off")
            continue

        # Choose a random image index from the list for the current class
        random_image_index = random.choice(indices_for_class)

        # Retrieve the image tensor and its corresponding label from the dataset
        image_tensor, _ = dataset_to_show[random_image_index]

        # Convert the tensor to a NumPy array and transpose dimensions for display
        img_to_display = image_tensor.numpy().transpose((1, 2, 0))

        # Rescale the pixel values from the normalized range to [0, 1] for proper visualization
        min_val = img_to_display.min()
        max_val = img_to_display.max()
        img_to_display = (img_to_display - min_val) / (max_val - min_val)

        # Get the name of the class corresponding to the class label
        class_name = class_names[class_label]

        # Display the image on the current subplot
        ax.imshow(img_to_display)

        # Set the title of the subplot to the capitalized class name
        ax.set_title(class_name.capitalize(), fontsize=16)
        # Turn off the axis for a cleaner look
        ax.axis("off")

    # Adjust subplot parameters for a tight layout
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    # Display the plot
    plt.show()


## NEW METHODS


def get_mean_std(dataset: Dataset) -> tuple:
    """Calculate the mean and standard deviation of a dataset."""
    preprocess = transforms.Compose(
        [transforms.Resize((256, 256)), transforms.ToTensor()]
    )

    total_pixels = 0
    sum_pixels = torch.zeros(3)

    mean_loader = tqdm(dataset, desc="Calculating mean")

    for img, _ in mean_loader:
        img_tensor = preprocess(img)
        pixels = img_tensor.view(3, -1)
        sum_pixels += pixels.sum(dim=1)
        total_pixels += pixels.size(1)

    mean = sum_pixels / total_pixels

    sum_squared_diff = torch.zeros(3)

    std_loader = tqdm(dataset, desc="Calculating std")

    for img, _ in std_loader:
        img_tensor = preprocess(img)
        pixels = img_tensor.view(3, -1)
        diff = pixels - mean.unsqueeze(1)
        sum_squared_diff += (diff**2).sum(dim=1)

    std = torch.sqrt(sum_squared_diff / total_pixels)

    return mean, std
