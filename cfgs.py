start_epoch = 1
epochs = 200
clamp = 2.0

# optimizer
lr = 1e-4
betas = (0.5, 0.999)
gamma = 0.5
weight_decay = 1e-5

# input settings
message_length = 64


# Train:
batch_size_train = 4
batch_size_valid = 1

# # Data Path
# VAL_PATH = '/home/ubuntu/DIV2K/DIV2K_train_HR'
# VAL_PATH = '/home/ubuntu/DIV2K/DIV2K_valid_HR'


# Data Path
TRAIN_PATH = '/home/ubuntu/COCO/train/train/'
VAL_PATH = '/home/ubuntu/COCO/valid/valid/'
TEST_PATH = '/home/ubuntu/COCO/test/test/'


format_train = 'jpg'
format_val = 'jpg'

# sgp1
MODEL_PATH_SGP1 = 'experiments/finetune/'

# sgp
MODEL_PATH = 'experiments/stage2_no_cl_no_clean/'

MODEL_PATH = 'experiments/stage2_no_cl_24start/'

suffix = '032'
train_continue = True






