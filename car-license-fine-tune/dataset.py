import torch
from torch.utils.data import Dataset
import torchvision.utils as vutils
import torchvision.transforms.functional as F
from PIL import Image
import os
import xml.etree.ElementTree as ET # Para leer los XML

# utils
import helper_utils as h_utils

# Building dataset for this specific dataset
class LicensePlateDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted(os.listdir(os.path.join(root_dir, 'images')))
        self.annotations = sorted(os.listdir(os.path.join(root_dir, 'annotations')))

    def __getitem__(self, idx):
        # load image
        img_path = os.path.join(self.root_dir,"images",self.image_files[idx])
        img = Image.open(img_path).convert("RGB")

        # load and read XML
        xml_path = os.path.join(self.root_dir,"annotations",self.annotations[idx])
        tree = ET.parse(xml_path)
        root = tree.getroot()

        # extract bounding box
        box = []
        for obj in root.findall('object'):
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            box.append([xmin, ymin, xmax, ymax])

        # conver to tensor
        boxes = torch.as_tensor(box, dtype=torch.float32)
        labels = torch.ones((len(boxes),), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels

        if self.transform:
            img = self.transform(img)
            
        # Ensure image is a tensor (scales to [0, 1] if converting from PIL)
        if not isinstance(img, torch.Tensor):
            img = F.to_tensor(img)

        return img, target

    def __len__(self):
        return len(self.image_files)



# test draw an image with bounding boxes
def draw_bouding_boxes(dataset, idx):
    img, target = dataset[idx]
    
    # If img is a PIL Image, convert it to a uint8 tensor (C, H, W)
    if isinstance(img, Image.Image):
        img_tensor = F.pil_to_tensor(img)
    else:
        # If it's already a tensor (e.g. from transform), ensure it's uint8 and (C, H, W)
        img_tensor = img
        if img_tensor.dtype != torch.uint8:
            # If it's float [0, 1], convert to uint8 [0, 255]
            if img_tensor.max() <= 1.0:
                img_tensor = (img_tensor * 255).to(torch.uint8)
            else:
                img_tensor = img_tensor.to(torch.uint8)

    # Convert labels to strings for better visualization
    labels = [str(label.item()) for label in target["labels"]]

    result = vutils.draw_bounding_boxes(image=img_tensor, boxes=target["boxes"], labels=labels, colors=["red"], width=3)
    h_utils.display_images(processed_image=result, figsize=(10,10))


# if __name__ == "__main__":
#     dataset = LicensePlateDataset(root_dir="./archive")
#     draw_bouding_boxes(dataset, idx=200)