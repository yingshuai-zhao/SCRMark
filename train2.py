from utils_.utils import *
import cfgs as c
from wm_models.msg_ed import Msg_ED

from wm_models.losses import WatermarkLoss, WatermarkDecodingConsistencyLoss
from pytorch_ssim import SSIM
import os
from tqdm import tqdm

from utils_.dataloader import trainloader_Loc,  validloader_Loc
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


def save_model(model, path_encoder_decoder):
        checkpoint = {
            'enc': model.encoder.state_dict(),
            'dec': model.decoder.state_dict(),
        }
        torch.save(checkpoint, path_encoder_decoder)

def load_model(model, path_encoder_decoder: str):
    checkpoint = torch.load(path_encoder_decoder, map_location=torch.device('cpu'))
    model.encoder.load_state_dict(checkpoint['enc'])
    model.decoder.load_state_dict(checkpoint['dec'])


msgdr = Msg_ED(c.message_length)

if c.train_continue:
    print(c.suffix)
    load_model(msgdr, c.MODEL_PATH + 'pth/' + 'msged_' + c.suffix + '.pt')

msgdr.to(device)

optim = torch.optim.Adam(list(msgdr.decoder.parameters()), lr=c.lr, betas=c.betas, eps=1e-6, weight_decay=c.weight_decay)

loss_func1 = WatermarkLoss(device, 1, 0.5, 3).to(device)

loss_consistent = WatermarkDecodingConsistencyLoss().to(device)

loss_func2 = torch.nn.MSELoss().to(device)
ssim_c = SSIM(window_size = 5).to(device)



if os.path.exists(c.MODEL_PATH + 'pth/') == False:
    os.makedirs(c.MODEL_PATH + 'pth/')
if os.path.exists(c.MODEL_PATH + 'logs/') == False:
    os.makedirs(c.MODEL_PATH + 'logs/')
if os.path.exists(c.MODEL_PATH + 'imgs/') == False:
    os.makedirs(c.MODEL_PATH + 'imgs/')

setup_logger('train', c.MODEL_PATH + 'logs/', 'train_', level=logging.INFO, screen=True, tofile=True)
logger_train = logging.getLogger('train')



for i_epoch in range(c.start_epoch, c.epochs+1):

    loss_history = []
    stego_loss_history = []
    cl_loss_history = []
    message_loss_history = []
    error_history = []
    error_history_clean = []

    msgdr.train()

    for j, imgs in enumerate(tqdm(trainloader_Loc)):

        imgs = imgs.to(device)

        Iw = torch.Tensor(np.random.choice(
            [0, 1], (c.batch_size_train, c.message_length))).to(device)

        Pw, imgs_w, features, Ir = msgdr(Iw, imgs)
        Pw_clean, imgs_w, features_clean, Ir_clean = msgdr(Iw, imgs, False)
    

        total_loss1, Lpattern, Lmessage1, Llpips = loss_func1(Pw, Ir, Iw, imgs, imgs_w)
        total_loss2, Lpattern, Lmessage2, Llpips = loss_func1(Pw_clean, Ir_clean, Iw, imgs, imgs_w)
        loss3 = loss_consistent(features, features_clean)

        main_loss = Lmessage1 + Lmessage2 + loss3 * 0.1

        main_loss.backward()

        optim.step()
        optim.zero_grad()


        with torch.no_grad():
            err = decoded_message_error_rate_batch(Ir, Iw)
            err_clean = decoded_message_error_rate_batch(Ir_clean, Iw)

        loss_history.append([main_loss.item(), 0.])
        stego_loss_history.append([Lpattern.item(), 0.])
        message_loss_history.append([Lmessage1.item(), 0.])
        cl_loss_history.append([loss3.item(), 0.])
        error_history.append([err, 0.])
        error_history_clean.append([err_clean, 0.])

        if j % 10 == 0:
            psnr_batch = psnr(imgs_w, imgs, 255)
            print(psnr_batch)
            save_valid_images(imgs, imgs_w, 4, i_epoch,
                                c.MODEL_PATH + 'imgs/')
            print(f"LossPattern: {Llpips.item():.4f} | "
                    f"LossConsistent: {loss3.item():.4f} | "
                    f"LossMessage: {Lmessage1.item():.4f} | "
                    f"ErrClean: {err_clean:.4f} | Err: {err:.4f}")

    epoch_losses = np.mean(np.array(loss_history), axis=0)
    stego_epoch_losses = np.mean(np.array(stego_loss_history), axis=0)
    message_epoch_losses = np.mean(np.array(message_loss_history), axis=0)
    cl_epoch_losses = np.mean(np.array(cl_loss_history), axis=0)
    error = np.mean(np.array(error_history), axis=0)
    error_clean = np.mean(np.array(error_history_clean), axis=0)


    logger_train.info(f"Learning rate: {optim.param_groups[0]['lr']}")
    logger_train.info(
        f"Train epoch {i_epoch}:   "
        f'Loss: {epoch_losses[0].item():.6f} | '
        f'Stego_Loss: {stego_epoch_losses[0].item():.6f} | '
        f'Message_Loss: {message_epoch_losses[0].item():.6f} | '
        f'CL_Loss: {cl_epoch_losses[0].item():.6f} | '
        f'Accuracy_clean:{1 - error_clean[0].item():.6f} |'
        f'Accuracy:{1 - error[0].item():.6f} |'
    )
    


    loss_history = []
    stego_loss_history = []
    message_loss_history = []
    error_history = []
    psnr_history = []
    ssim_history = []
    #################
    #     valid:    #
    #################
    msgdr.eval()
    with torch.no_grad():
        for j, imgs in enumerate(tqdm(validloader_Loc)):
            imgs = imgs.to(device)

            Iw = torch.Tensor(np.random.choice([0, 1], (c.batch_size_valid, c.message_length))).to(device)
            
            if i_epoch <= 5:
                Pw, imgs_w, features, Ir = msgdr(Iw, imgs, False)

            else:
                Pw, imgs_w, features, Ir = msgdr(Iw, imgs)


            total_loss, Lpattern, Lmessage, Llpips = loss_func1(Pw, Ir, Iw, imgs, imgs_w)

            error_rate = decoded_message_error_rate_batch(Ir, Iw)

            psnr_batch = psnr(imgs_w, imgs, 255)
            ssim  = ssim_c(imgs_w, imgs)

            loss_history.append([total_loss.item(), 0.])
            stego_loss_history.append([Lpattern.item(), 0.])
            message_loss_history.append([Lmessage.item(), 0.])
            error_history.append([error_rate, 0.])
            psnr_history.append([psnr_batch, 0.])
            ssim_history.append([ssim.item(), 0.])


        epoch_losses = np.mean(np.array(loss_history), axis=0)
        stego_epoch_losses = np.mean(np.array(stego_loss_history), axis=0)
        message_epoch_losses = np.mean(np.array(message_loss_history), axis=0)
        error = np.mean(np.array(error_history), axis=0)
        psnr_epoch = np.mean(np.array(psnr_history), axis=0)
        ssim_epoch = np.mean(np.array(ssim_history), axis=0)

        logger_train.info(f"Learning rate: {optim.param_groups[0]['lr']}")
        logger_train.info(
            f"Valid epoch {i_epoch}:   "
            f'PSNR: {psnr_epoch[0].item():.6f} | '
            f'SSIM: {ssim_epoch[0].item():.6f} | '
            f'Wrs_Loss: {epoch_losses[0].item():.6f} | '
            f'Message_Loss: {message_epoch_losses[0].item():.6f} | '
            f'Accuracy:{1 - error[0].item():.6f} |'
        )

        save_valid_images(imgs, imgs_w, 4, i_epoch, c.MODEL_PATH + 'imgs/')

        save_model(msgdr, c.MODEL_PATH + 'pth/' + 'msged_' + '%.3i' % i_epoch + '.pt')
