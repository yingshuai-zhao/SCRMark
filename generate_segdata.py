# ------------------------------------------------------------------------
# Copyright (2023) Bytedance Inc. and/or its affiliates
# ------------------------------------------------------------------------
from tqdm import tqdm
import cv2
import cfgs as c
from argparse import ArgumentParser
from wm_models.msg_ed import Msg_ED
from utils_.utils import setup_seed
from utils_.dataset import *
from pathlib import Path
from utils_.dataloader import trainloader, validloader
setup_seed(16)

def draw_mask_t(height, width, h_coor, w_coor, splitSize, image=None):
    if image is None:
        image = torch.zeros((height,width))
    for i in range(len(h_coor)):
        image[h_coor[i]-splitSize//2:h_coor[i]+splitSize//2,w_coor[i]-splitSize//2:w_coor[i]+splitSize//2] = 1
    return image.unsqueeze(0).unsqueeze(0)

def padding_save(img, mask, batch_idx, out_path):
    h, w, c = img.shape
    if h > 384 and w > 384:
        tmp_img = np.ones((h + 128, w + 128, 3))*255 if random.choice([0, 1]) else np.zeros((h + 128, w + 128, 3))
        tmp_mask = np.zeros((h + 128, w + 128))
    elif h <= 384 and w > 384:
        tmp_img = np.ones((512, w + 128, 3))*255 if random.choice([0, 1]) else np.zeros((512, w + 128, 3))
        tmp_mask = np.zeros((512, w + 128))
    elif h > 384 and w <= 384:
        tmp_img = np.ones((h + 128, 512, 3))*255 if random.choice([0, 1]) else np.zeros((h + 128, 512, 3))
        tmp_img = np.zeros((h + 128, 512, 3))
        tmp_mask = np.zeros((h + 128, 512))
    else:
        tmp_img = np.ones((512, 512, 3))*255 if random.choice([0, 1]) else np.zeros((512, 512, 3))
        tmp_img = np.zeros((512, 512, 3))
        tmp_mask = np.zeros((512, 512))
    tmp_img[:h, :w, :] = img
    tmp_mask[:h, :w] = mask
    if os.path.exists('{}/img/'.format(out_path)) == False:
        os.makedirs('{}/img/'.format(out_path))
    if os.path.exists('{}/mask/'.format(out_path)) == False:
        os.makedirs('{}/mask/'.format(out_path))
    cv2.imwrite('{}/img/{}.png'.format(out_path, batch_idx), tmp_img[..., ::-1])
    cv2.imwrite('{}/mask/{}.png'.format(out_path, batch_idx), tmp_mask)

def load_model(model, path_encoder_decoder: str):
    checkpoint = torch.load(path_encoder_decoder, map_location=torch.device('cpu'))
    model.encoder.load_state_dict(checkpoint['enc'])
    model.decoder.load_state_dict(checkpoint['dec'])


def encode(encoder, images, messages, splitSize=256, gap=80):
    """
    Encode image with uniformly distributed watermark blocks
    """

    with torch.no_grad():
        batch_size, channels, H, W = images.shape

        if isinstance(messages, np.ndarray):
            messages = torch.Tensor(messages)
            messages = messages.to(device)

        Pw = encoder(messages)

        Pw_r = F.interpolate(
            Pw,
            size=(splitSize, splitSize),
            mode='bilinear',
            align_corners=False
        )

        Pw_r = torch.clamp(Pw_r, -0.011, 0.011)

        Pw_r[:, 1, :, :] = Pw_r[:, 1, :, :] * 0.2

        num_blocks_h = max(1, int(np.ceil((H - splitSize) / (splitSize + gap))) + 1)
        num_blocks_w = max(1, int(np.ceil((W - splitSize) / (splitSize + gap))) + 1)

        template_H = num_blocks_h * splitSize + (num_blocks_h - 1) * gap
        template_W = num_blocks_w * splitSize + (num_blocks_w - 1) * gap

        template = torch.zeros(batch_size, channels, template_H, template_W, device=images.device)

        mask = np.zeros((H, W), dtype=np.uint8)

        for i in range(num_blocks_h):
            for j in range(num_blocks_w):
                y0 = i * (splitSize + gap)
                x0 = j * (splitSize + gap)
                template[:, :, y0:y0 + splitSize, x0:x0 + splitSize] = Pw_r
                mask[y0:y0 + splitSize, x0:x0 + splitSize] = 255
        
        
        # Crop the template to match the original image size
        watermarked_images = images + template[:, :, :H, :W]

        watermarked_images.clamp(-1, 1)
        
        # Also crop the mask to match the original image size
        mask = mask[:H, :W]
        
        return watermarked_images, mask


def encode0(encoder, images, messages, splitSize=256, gap=80):
    """
    Encode image with uniformly distributed watermark blocks
    """

    with torch.no_grad():
        batch_size, channels, H, W = images.shape

        mask = np.zeros((H, W), dtype=np.uint8)

        # Crop the template to match the original image size
        watermarked_images = images
        watermarked_images.clamp(-1, 1)
        
        return watermarked_images, mask


if __name__ == '__main__':
    parser = ArgumentParser(description='Running code')
    parser.add_argument('--img_path', type=str, default="./")
    parser.add_argument('--out_path', type=str, default="./")
    args = parser.parse_args()

    message_length = 64

    # select device
    device = torch.device('cuda:1' if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 创建自定义数据集类，保持原始尺寸
    class CustomDataset(torch.utils.data.Dataset):
        def __init__(self, img_dir, transform=None):
            self.img_dir = Path(img_dir)
            self.img_paths = list(self.img_dir.glob('*.*'))
            self.transform = transform

        def __len__(self):
            return len(self.img_paths)

        def __getitem__(self, idx):
            img_path = self.img_paths[idx]
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image

    # 创建数据加载器
    dataset = CustomDataset(args.img_path, transform=transform)
    val_loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True)

    # Build model...
    msgdr = Msg_ED(message_length)

    load_model(msgdr, 'weights/wm.pt')
    msgdr.to(device)

    test_count = 0 # 如果有多个数据集，可以通过设置该参数让各数据集不相互覆盖

    for batch_idx, batch_data in enumerate(tqdm(val_loader)):

        images = batch_data
        images = images.to(device)
        messages = np.random.choice([0, 1], (images.shape[0], message_length))
        ori_messages = torch.Tensor(np.copy(messages)).to(device)
        h, w = images.shape[2], images.shape[3]

        encoded_images, en_mask = encode(msgdr.encoder, images, messages, 256, 80)

        images = (images.cpu().numpy() + 1) / 2 * 255
        images = np.transpose(images, (0, 2, 3, 1))[0]
        images = images.astype(np.uint8)

        encoded_images = (encoded_images.cpu().numpy() + 1) / 2 * 255
        encoded_images = np.transpose(encoded_images, (0, 2, 3, 1))[0]
        encoded_images = encoded_images.astype(np.uint8)

        # 在循环前创建目录
        out_path = Path(args.out_path)
        img_dir = out_path / 'img'
        mask_dir = out_path / 'mask'
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        padding_save(encoded_images, en_mask, batch_idx+test_count, args.out_path)