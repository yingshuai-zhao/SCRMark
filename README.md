<div align="center">
<h1>SCRMark: Screen-to-Camera Resilient Watermarking for Arbitrary Displayed Content</h1>
</div>

## Introduction

This repository contains the official implementation for the paper titled "SCRMark: Screen-to-Camera Resilient Watermarking for Arbitrary Display Content".

## Pre-trained Weights

We provide the pre-trained weights. Download the entire folder from Google Drive:

**[Download Pre-trained Weights]**
[https://drive.google.com/drive/folders/1gn2SUT17scWcE1BE6ql-cEYIt3PQFH7P?usp=drive_link](https://drive.google.com/drive/folders/1gn2SUT17scWcE1BE6ql-cEYIt3PQFH7P?usp=drive_link)

Put the downloaded files into the `./weights/` folder.

## Test

```bash
python evaluate.py
```

Put original images in original_imgs/. Name them in numeric order (e.g. 1.png, 2.png, ...), since messages are matched by this index. To test screen-captured images, put them in captured_imgs/ and use the same filenames as their originals (e.g. 1.png → 1.png or 1.jpg, etc). If captured_imgs/ is empty, the script decodes the watermarked images in encoded_imgs/ instead. 
