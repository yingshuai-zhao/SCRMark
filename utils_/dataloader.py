import glob
from PIL import Image
from natsort import natsorted
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
import cfgs as c
import random
import torch.nn.functional as F
import torch


def to_rgb(image):
    rgb_image = Image.new("RGB", image.size)
    rgb_image.paste(image)
    return rgb_image

class Screen_Mark_Dataset(Dataset):
    def __init__(self, transforms, mode="train"):
        self.transform = transforms
        self.mode = mode
        if mode == 'train':
            self.files = natsorted(sorted(glob.glob(c.TRAIN_PATH + "/*." + c.format_train)))
        elif mode == 'screen':
            self.files = natsorted(sorted(glob.glob('./screenshots/' + "/*." + 'png')))
        elif mode == 'val':
            self.files = natsorted(sorted(glob.glob(c.VAL_PATH + "/*." + c.format_val)))
        elif mode == 'test':
            self.files = natsorted(sorted(glob.glob(c.TEST_PATH + "/*." + c.format_val)))

    def __getitem__(self, index):
        try:
            image = Image.open(self.files[index])
            image = to_rgb(image)
            item = self.transform(image)
            return item
        except:
            return self.__getitem__(index + 1)

    def __len__(self):
        return len(self.files)


def custom_collate_fn(batch):
    target_height = 780
    target_width = 1080

    images = [F.interpolate(
                item.unsqueeze(0),
                size=(target_height, target_width),
                mode='bilinear',
                align_corners=False
            ).squeeze(0) for item in batch]
    return torch.stack(images)

transform = T.Compose([
    T.ToTensor(),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

transform_val = T.Compose([
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

trainloader = DataLoader(
    Screen_Mark_Dataset(transforms=transform, mode="train"),
    batch_size=c.batch_size_train,
    shuffle=True,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
    collate_fn=custom_collate_fn
)

# Test Dataset loader
validloader = DataLoader(
    Screen_Mark_Dataset(transforms=transform_val, mode="val"),
    batch_size=c.batch_size_valid,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
    collate_fn=custom_collate_fn
)

testloader = DataLoader(
    Screen_Mark_Dataset(transforms=transform_val, mode="test"),
    batch_size=c.batch_size_valid,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
    collate_fn=custom_collate_fn
)

crop_size = 256

transform_ = T.Compose([
    T.ToTensor(),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomCrop((crop_size, crop_size)),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

transform_val_ = T.Compose([
    T.ToTensor(),
    T.CenterCrop((crop_size, crop_size)),
    # T.Resize((crop_size, crop_size)),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


trainloader_Loc = DataLoader(
    Screen_Mark_Dataset(transforms=transform_, mode="train"),
    batch_size=c.batch_size_train,
    shuffle=True,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
)

trainloader_Loc_1 = DataLoader(
    Screen_Mark_Dataset(transforms=transform_, mode="screen"),
    batch_size=c.batch_size_train,
    shuffle=True,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
)

# Test Dataset loader
validloader_Loc = DataLoader(
    Screen_Mark_Dataset(transforms=transform_val_, mode="val"),
    batch_size=c.batch_size_valid,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
)

validloader_Loc_test = DataLoader(
    Screen_Mark_Dataset(transforms=transform_val_, mode="val"),
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
)

testloader_ori_Loc = DataLoader(
    Screen_Mark_Dataset(transforms=transform_val_, mode="test"),
    batch_size=c.batch_size_valid,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
    drop_last=True,
)


class Test_Dataset(Dataset):
    def __init__(self, transforms, path):
        self.transform = transforms

        self.files = natsorted(sorted(glob.glob(path + "/*.jpg")))

    def __getitem__(self, index):
        try:
            image = Image.open(self.files[index])
            image = to_rgb(image)
            item = self.transform(image)
            return item
        except:
            return self.__getitem__(index + 1)

    def __len__(self):
        return len(self.files)


transform_test_ = T.Compose([
    T.ToTensor(),
    T.Resize((crop_size, crop_size)),
    # T.Resize(crop_size),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

# Test Dataset loader
testloader_Loc = DataLoader(
    Test_Dataset(transforms=transform_test_, path='./real_test/'),
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
)

testloader_Loc1= DataLoader(
    Test_Dataset(transforms=transform_test_, path='./capture/'),
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
)


testloader_Loc_val = DataLoader(
    Test_Dataset(transforms=transform_test_, path='./capture/'),
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=8,
)