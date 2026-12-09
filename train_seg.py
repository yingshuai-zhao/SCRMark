# ------------------------------------------------------------------------
# Copyright (2023) Bytedance Inc. and/or its affiliates
# ------------------------------------------------------------------------
import argparse
from utils_.dataset import *
from wm_models.seg_model import U2NET
from utils_.utils import *
import logging
from tqdm import tqdm
from torchmetrics import AUROC

device = torch.device('cuda:1' if torch.cuda.is_available() else "cpu")

def setup_seed(seed):
    """
    set random seed
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)

def calculate_f1(pred, mask):
    pred = torch.sigmoid(pred)
    threshold = 0.5
    pred_binary = (pred > threshold).float()

    tp = (pred_binary * mask).sum(dim=(1, 2, 3))
    fp = (pred_binary * (1 - mask)).sum(dim=(1, 2, 3))
    fn = ((1 - pred_binary) * mask).sum(dim=(1, 2, 3))

    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)
    return f1.mean()


def calculate_auc(pred, mask):
    pred = torch.sigmoid(pred)
    pred = pred.view(-1)    # 将每个样本展平为1D
    mask = mask.view(-1).round().long()  # 将每个样本展平为1D

    # 初始化AUROC对象
    auroc = AUROC(task="binary")
    # 计算AUC
    auc = auroc(pred, mask)
    return auc

def calculate_iou(pred, mask):
    pred  = torch.sigmoid(pred)
    inter = (pred*mask).sum(dim=(2,3))
    union = (pred+mask).sum(dim=(2,3))
    iou  = (inter+1)/(union-inter+1)
    return iou.mean()



bce_loss = torch.nn.BCEWithLogitsLoss(reduce=False)
def muti_bce_loss_fusion(d0, d1, d2, d3, d4, d5, d6, labels_v):
    loss0 = bce_loss(d0, labels_v) * (labels_v + 1)
    loss1 = bce_loss(d1, labels_v) * (labels_v + 1)
    loss2 = bce_loss(d2, labels_v) * (labels_v + 1)
    loss3 = bce_loss(d3, labels_v) * (labels_v + 1)
    loss4 = bce_loss(d4, labels_v) * (labels_v + 1)
    loss5 = bce_loss(d5, labels_v) * (labels_v + 1)
    loss6 = bce_loss(d6, labels_v) * (labels_v + 1)
    loss = torch.mean(3*loss0 + 0.25 * (loss1 + loss2 + loss3 + loss4 + loss5 + loss6))
    return loss


def iou_loss(pred, mask):
    pred  = torch.sigmoid(pred)
    inter = (pred*mask).sum(dim=(2,3))
    union = (pred+mask).sum(dim=(2,3))
    iou  = 1-(inter+1)/(union-inter+1)
    return iou.mean()


def muti_iou_loss_fusion(d0, d1, d2, d3, d4, d5, d6, labels_v):
    iou0 = iou_loss(d0, labels_v)
    iou1 = iou_loss(d1, labels_v)
    iou2 = iou_loss(d2, labels_v)
    iou3 = iou_loss(d3, labels_v)
    iou4 = iou_loss(d4, labels_v)
    iou5 = iou_loss(d5, labels_v)
    iou6 = iou_loss(d6, labels_v)
    loss = torch.mean(3*iou0 + 0.25*(iou1 + iou2 + iou3 + iou4 + iou5 + iou6))
    return loss

def train_epoch(train_loader, model, optimizer, epoch, logger_train):
    model.train()
    train_bce_loss = 0.
    train_iou_loss = 0.
    for i, (image, target, index, _) in enumerate(tqdm(train_loader)):
        image, target = image.to(device), target.to(device)
        d0, d1, d2, d3, d4, d5, d6 = model(image)
        loss_bce = muti_bce_loss_fusion(d0, d1, d2, d3, d4, d5, d6, target)
        loss_iou = muti_iou_loss_fusion(d0, d1, d2, d3, d4, d5, d6, target) * 0.1
        loss = loss_bce + loss_iou

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_bce_loss += loss_bce.item()
        train_iou_loss += loss_iou.item()

    print("[Train]Epoch: {}, BCE loss: {}, ".format(epoch, train_bce_loss))
    print("[Train]Epoch: {}, IOU loss: {}, ".format(epoch, train_iou_loss))
    logger_train.info(f"Learning rate: {optimizer.param_groups[0]['lr']}")
    logger_train.info(
        f"Train epoch {epoch}:   "
        f' BCE loss: {train_bce_loss/90:.6f} | '
        f'IOU loss: {train_iou_loss/90:.6f} | '
    )
    save_images(d0, args.output_path + '/masks/' + str(epoch) + '_.png')
        
    return None


def testcheckpoint(test_loader, model, epoch, logger_train):
    model.eval()
    # val_bce_loss = 0.
    iou_total = 0.
    f1_total = 0.
    auc_total = 0.
    with torch.no_grad():
        for i, (data, target, index,_) in enumerate(tqdm(test_loader)):
            data, target = data.to(device), target.to(device)
            d0, d1, d2, d3, d4, d5, d6 = model(data)
            iou = calculate_iou(d0, target)
            iou_total += iou.item()
            f1 = calculate_f1(d0, target)
            f1_total += f1.item()
            auc = calculate_auc(d0, target)
            auc_total += auc.item()

    save_images(d0, args.output_path + '/masks/' + str(epoch) + '.png')

    logger_train.info(
        f"Valid epoch {epoch}:   "
        f' IOU: {iou_total/i:.6f} | '
        f' F1: {f1_total/i:.6f} | '
        f'AUC: {auc_total/i:.6f} | '
    )
        
    return None


def save_checkpoint(state, file_name):
    torch.save(state, file_name)



# Training settings
parser = argparse.ArgumentParser(description='option')
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--epochs', type=int, default=500)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--momentum', type=float, default=0.9)
parser.add_argument('--H', type=int, default=512)
parser.add_argument('--W', type=int, default=512)
parser.add_argument('--start-epoch', default=0, type=int, help='manual epoch number (useful on restarts)')
parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay (default: 1e-4)')
parser.add_argument('-optimtype', type=str, default='Adamw', help='SGD,Adam,Adamx,Adamw')
parser.add_argument('-lr_schedulertype', type=str, default='CosineAnnealingWarmRestarts', help='CosineAnnealingWarmRestarts,MultiStepLR,ReduceLROnPlateau,CyclicLR')
parser.add_argument('--train_path', type=str, default='./')
parser.add_argument('--val_path', type=str, default='./')
parser.add_argument('--output_path', type=str, default='./')


def main(args):
    if os.path.exists(args.output_path + '/pth/') == False:
        os.makedirs(args.output_path + '/pth/')
    if os.path.exists(args.output_path + '/logs/') == False:
        os.makedirs(args.output_path + '/logs/')
    if os.path.exists(args.output_path + '/masks/') == False:
        os.makedirs(args.output_path + '/masks/')


    # build model
    load_e = 1345

    model = U2NET(mode='train')
    checkpoint =  torch.load('./experiments/seg_Unet/checkpoint/seg_{}.pth'.format(load_e), map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)

    # select optimizer
    if args.optimtype == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    elif args.optimtype == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), args.lr, weight_decay=args.weight_decay)
    elif args.optimtype == 'Adamx':
        optimizer = torch.optim.Adamax(model.parameters(), args.lr, weight_decay=args.weight_decay)
    elif args.optimtype == 'Adamw':
        optimizer = torch.optim.AdamW(model.parameters(), args.lr, weight_decay=args.weight_decay)

    # select scheduler
    if args.lr_schedulertype == 'MultiStepLR':
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[20, 40, 60, 80], gamma=0.1)
    elif args.lr_schedulertype == 'CosineAnnealingWarmRestarts':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=5, T_mult=2)
    elif args.lr_schedulertype == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
    elif args.lr_schedulertype == 'CyclicLR':
        scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=(1 / 4) * args.lr, max_lr=args.lr, cycle_momentum=True)


    train_set_sim = SegDataset_Sim(path_wm='./segdata/train_segdata64_40/img/', path_mask='./segdata/train_segdata64_40/mask/', tmp_path='tmp2')
    train_loader_sim = DataLoader(train_set_sim, batch_size=args.batch_size, num_workers=8,shuffle=True)

    val_set = SegDataset_Sim(path_wm='./segdata/valid_segdata64_40/img/', path_mask='./segdata/valid_segdata64_40/mask/', tmp_path='tmp2')
    val_loader = DataLoader(val_set, batch_size=1, num_workers=8,shuffle=True)

    setup_logger('train', args.output_path+'/logs/', 'seg_', level=logging.INFO, screen=True, tofile=True)
    logger_train = logging.getLogger('train')


    for epoch in range(load_e+1, args.epochs+1):
        print(epoch, "Begining: ")
        train_epoch(train_loader_sim, model, optimizer, epoch, logger_train)
        scheduler.step()

        testcheckpoint(val_loader, model, epoch, logger_train)

        save_checkpoint({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
        }, args.output_path+'/pth/'+'/seg_' + str(epoch) + '.pth')


if __name__ == '__main__':
    setup_seed(20)
    args = parser.parse_args()
    main(args)

