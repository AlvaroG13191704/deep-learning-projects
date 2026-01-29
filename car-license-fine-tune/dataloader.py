from torch.utils.data import Dataset, DataLoader, random_split

# crear subsets
class TransformSubset(Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform
        
    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y
        
    def __len__(self):
        return len(self.subset)

def get_dataloaders(dataset: Dataset, batch_size: int = 32, train_split:float = 0.8, test_split: float = 0.2, main_transform=None) -> tuple:
    """Creates DataLoaders for training, validation, and testing datasets."""
    # calculate sizes for splits
    total_size = len(dataset)
    train_size = int(total_size *train_split)
    test_size = total_size - train_size

    # split the dataset
    train_subset, test_subset = random_split(dataset, [train_size, test_size])

    # set the transforms to each dataset
    train_data = TransformSubset(train_subset, transform=main_transform)
    test_data = TransformSubset(test_subset, transform=main_transform)

    # Custom collate function for object detection (handles lists of images/targets)
    def collate_fn(batch):
        return tuple(zip(*batch))

    # create DataLoaders
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, test_loader