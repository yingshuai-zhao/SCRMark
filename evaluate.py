from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import os
import re
import kornia
from wm_models.seg_model import U2NET
from wm_models.msg_ed import Msg_ED
from utils import *
from seg import obtain_wm_blocks
import lpips



setup_seed(30)

def encode(encoder, images, messages, splitSize=256, gap=80):
    """
    Encode image with uniformly distributed watermark blocks, centered in the image.
    """
    with torch.no_grad():
        a = 0.014

        if isinstance(messages, np.ndarray):
            messages = torch.Tensor(messages)
            messages = messages.to(device)

        batch_size, channels, H, W = images.shape
        
        watermark_template = torch.ones_like(images) * -0.01
        
        max_rows = (H - splitSize) // (splitSize + gap) + 1 if H >= splitSize else 0
        max_cols = (W - splitSize) // (splitSize + gap) + 1 if W >= splitSize else 0
        
        if max_rows <= 0 or max_cols <= 0:
            return images, [], [], 0.0
        
        total_height = (max_rows - 1) * (splitSize + gap) + splitSize
        total_width  = (max_cols - 1) * (splitSize + gap) + splitSize
        
        offset_h = (H - total_height) // 2
        offset_w = (W - total_width) // 2
        
        h_coor = []
        w_coor = []

        first_center_h = offset_h + splitSize // 2
        first_center_w = offset_w + splitSize // 2
        
        for i in range(max_rows):
            h = first_center_h + i * (splitSize + gap)
            for j in range(max_cols):
                w = first_center_w + j * (splitSize + gap)
                h_coor.append(h)
                w_coor.append(w)

        for i in range(len(h_coor)):
            x1 = h_coor[i] - splitSize // 2
            x2 = h_coor[i] + splitSize // 2
            y1 = w_coor[i] - splitSize // 2
            y2 = w_coor[i] + splitSize // 2
            
            message_batch = messages.repeat(images.shape[0], 1)
            Pw = encoder(message_batch)
            
            Pw_r = F.interpolate(
                Pw,
                size=(splitSize, splitSize),
                mode='bilinear',
                align_corners=False
            )
            Pw_r = torch.clamp(Pw_r, -a, a)
            Pw_r[:, 1, :, :] = Pw_r[:, 1, :, :] * 0.2
            
            watermark_template[:, :, x1:x2, y1:y2] = Pw_r

        watermarked_images = images + watermark_template

        return watermarked_images

    
def decode(decoder, noised_images, seg_model, name):
    """
    Decode images or noised images
    """
    with torch.no_grad():
        noised_blocks = obtain_wm_blocks(noised_images, seg_model, name)
        decode_messages = []
        n = 1
        for _ in range(0, len(noised_blocks), n):
            m, _ = decoder(noised_blocks[_:_+n])
            decode_messages.append(m)
        decode_messages = torch.vstack(decode_messages)
    
    return decode_messages

def message_evaluate(messages, decode_messages, mode='mean'):
    """
    mode: mean, min, fusion
    return the bit error rate between messages and decode_messages
    """
    error_rate_bit = decoded_message_error_rate_bit_batch(messages, decode_messages, mode)

    return error_rate_bit

def image_quality_evalute(images, encode_images):
    """
    evaluate the visual quality
    """
    # calculate psnr and ssim
    psnr = -kornia.losses.psnr_loss(encode_images.detach(), images, max_val=2.).item()
    ssim = 1 - 2 * kornia.losses.ssim_loss(encode_images.detach(), images, max_val=1., window_size=5, reduction="mean").item()
  
    return psnr, ssim

def search_dir_file(rootdir):
    """
    return image file path in natural sorting order
    """
    allfile = []

    names = []
    
    list_dir = os.listdir(rootdir)
    
    def natural_sort_key(s):
        return [int(text) if text.isdigit() else text.lower() 
                for text in re.split(r'(\d+)', s)]
    
    for dir_or_file in sorted(list_dir, key=natural_sort_key):
        filePath = os.path.join(rootdir, dir_or_file)
        if os.path.isfile(filePath):
            if os.path.basename(filePath).lower().endswith(('.jpg', '.png', '.jpeg')):
                allfile.append(filePath)
                names.append(dir_or_file)
        elif os.path.isdir(filePath):
            allfile.extend(search_dir_file(filePath))
        else:
            print('not file and dir ' + os.path.basename(filePath))
    
    return allfile, names


if __name__ == '__main__':
    # select device
    device = torch.device('cuda:0' if torch.cuda.is_available() else "cpu")

    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
            ])
    
    wm_path = './weights/wm.pt'
    seg_path = './weights/seg.pt'
    message_length = 64

    wm_model = Msg_ED(message_length)

    load_model(wm_model, wm_path)
    wm_model.to(device)
    wm_model.eval()


    seg_model = U2NET(mode='eval')
    checkpoint = torch.load(seg_path, map_location='cpu')
    seg_model.load_state_dict(checkpoint['state_dict'])
    seg_model.to(device)
    seg_model.eval()

    ori_path = 'original_imgs'
    out_path = 'encoded_imgs'
    captured_path = 'captured_imgs'

    val_loader, _ = search_dir_file(ori_path)

    print("================Encoding================")
    messages_all = []
    psnr_all = []
    ssim_all = []
    lpips_all = []
    for batch_idx, batch_data in enumerate(tqdm(val_loader)):
        images = [transform(Image.open(idx).convert('RGB')) for idx in [batch_data]]
        images = torch.stack(images, dim=0)
        images = images.to(device)

        messages = np.random.choice([0, 1], (images.shape[0], message_length))
        ori_messages = torch.Tensor(np.copy(messages)).to(device)
        messages_all.append(ori_messages)

        # add watermark
        encoded_images = encode(wm_model.encoder, images, messages, splitSize=256, gap=80)
        encoded_images = torch.clamp(encoded_images, -1, 1)

        psnr_, ssim = image_quality_evalute(images, encoded_images)
        
        psnr_all.append(psnr_)
        ssim_all.append(ssim)
        
        lpips_ = loss_fn_vgg(images, encoded_images)
        lpips_all.append(lpips_.item())

        print(psnr_, ssim, lpips_.item())
        
        if os.path.exists(out_path) == False:
            os.makedirs(out_path)

        name = os.path.splitext(os.path.basename(batch_data))[0]

        save_images((encoded_images+1)/2, out_path+'/{}.png'.format(name))


    messages_all = torch.vstack(messages_all)
    torch.save(messages_all, out_path+'/msg.pth')
    os.makedirs(captured_path, exist_ok=True) 
    torch.save(messages_all, captured_path+'/msg.pth')
    print('psnr: {}\t ssim: {}\t lpips: {}\t len:{}'.format(np.mean(psnr_all), np.mean(ssim_all), np.mean(lpips_all), len(psnr_all)))



    print("================Decoding================")
    noise_loader, names = search_dir_file(captured_path)
    if len(noise_loader) == 0:
        print('test_path = out_path')
        test_path = out_path
        noise_loader, names = search_dir_file(out_path)
    else:
        print('test_path = captured_path')
        test_path = captured_path

    messages_all = torch.load(test_path + '/msg.pth', map_location=torch.device('cpu'))
    messages_all = messages_all.to(device) 

    print("================Test:==============")
    bit_accuracy_min = []
    bit_accuracy_mean = []
    bit_accuracy = []

    messages_all_re = []
    
    for batch_idx, batch_data in enumerate(tqdm(noise_loader)):

        curr_img_path = noise_loader[batch_idx:batch_idx+1]
        name = names[batch_idx:batch_idx+1]

        n1 = name[0].index('.')
        num = int(name[0][:n1])

        ori_messages = messages_all[num-1:num].to(device)

        # decode
        captured_images = [transform(Image.open(idx).convert('RGB')) for idx in noise_loader[batch_idx:batch_idx+1]]
        captured_images = torch.stack(captured_images, dim=0)
        captured_images = captured_images.to(device)

        decode_messages = decode(wm_model.decoder, captured_images, seg_model, str(num))

        # evaluate
        decode_messages = messgae_fusion(decode_messages)

        bit_error = message_evaluate(ori_messages, decode_messages, mode='fusion')

        print('\nOri_Message: ', ori_messages, '\nPre_Message: ', (torch.nn.Sigmoid()(decode_messages[0]) > 0.5).int(), '\nBit_ACC: {}'.format(1-bit_error))

        bit_accuracy.append(1-bit_error)

    print('Bit_ACC_Mean: {}'.format(np.mean(bit_accuracy)))