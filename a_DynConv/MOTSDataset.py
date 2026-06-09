import os
import os.path as osp
import numpy as np
import random
import collections
import torch
import torchvision
import cv2
from torch.utils import data
import matplotlib.pyplot as plt
import nibabel as nib
from skimage.transform import resize
import SimpleITK as sitk
import math


def _nii_to_numpy(img):
    # nibabel >= 5 removed get_data(); this preserves the on-disk dtype.
    return np.asanyarray(img.dataobj)
try:
    from batchgenerators.transforms.abstract_transforms import Compose
except ImportError:
    from batchgenerators.transforms import Compose
from batchgenerators.transforms.spatial_transforms import SpatialTransform, MirrorTransform
from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform, GammaTransform, \
    BrightnessTransform, ContrastAugmentationTransform
from batchgenerators.transforms.noise_transforms import GaussianNoiseTransform, GaussianBlurTransform
from batchgenerators.transforms.resample_transforms import SimulateLowResolutionTransform


class MOTSDataSet(data.Dataset):
    def __init__(self, root, list_path, max_iters=None, crop_size=(64, 192, 192), mean=(128, 128, 128), scale=True,
                 mirror=True, ignore_label=255, tumor_crop_prob=0.6):
        self.root = root
        self.list_path = list_path
        self.crop_d, self.crop_h, self.crop_w = crop_size
        self.scale = scale
        self.ignore_label = ignore_label
        self.mean = mean
        self.is_mirror = mirror
        self.tumor_crop_prob = tumor_crop_prob
        self.img_ids = [i_id.strip().split() for i_id in open(self.root + self.list_path)]
        self.repeat = 1
        if max_iters is not None:
            # Avoid duplicating preprocessing work and log spam by repeating at indexing time.
            self.repeat = int(np.ceil(float(max_iters) / len(self.img_ids)))
        self.files = []

        spacing = {
            0: [0.8, 0.8, 1.5],
            1: [0.8, 0.8, 1.5],
            2: [0.8, 0.8, 1.5],
            3: [0.8, 0.8, 1.5],
            4: [0.8, 0.8, 1.5],
            5: [0.8, 0.8, 1.5],
            6: [0.8, 0.8, 1.5],
        }

        print("Start preprocessing....")
        for item in self.img_ids:
            print(item)
            image_path, label_path = item
            task_id = int(image_path[16 + 5])
            if task_id != 1:
                name = osp.splitext(osp.basename(label_path))[0]
            else:
                name = label_path[31 + 5:41 + 5]
            img_file = osp.join(self.root, image_path)
            label_file = osp.join(self.root, label_path)
            label = _nii_to_numpy(nib.load(label_file))
            boud_h, boud_w, boud_d = np.where(label >= 1)
            tumor_bbx = self._get_tumor_bbx(label, task_id)
            self.files.append({
                "image": img_file,
                "label": label_file,
                "name": name,
                "task_id": task_id,
                "spacing": spacing[task_id],
                "bbx": [boud_h, boud_w, boud_d],
                "tumor_bbx": tumor_bbx,
            })
        if self.repeat == 1:
            print('{} images are loaded!'.format(len(self.img_ids)))
        else:
            print('{} unique images are loaded! repeat={} (effective {} samples)'.format(
                len(self.img_ids), self.repeat, len(self.img_ids) * self.repeat))

    def __len__(self):
        return len(self.files) * self.repeat

    def truncate(self, CT, task_id):
        min_HU = -325
        max_HU = 325
        subtract = 0
        divide = 325.

        # truncate
        CT[np.where(CT <= min_HU)] = min_HU
        CT[np.where(CT >= max_HU)] = max_HU
        CT = CT - subtract
        CT = CT / divide
        return CT

    def id2trainId(self, label, task_id):
        if task_id == 0 or task_id == 1 or task_id == 3:
            organ = (label >= 1)
            tumor = (label == 2)
        elif task_id == 2:
            organ = (label == 1)
            tumor = (label == 2)
        elif task_id == 4 or task_id == 5:
            organ = None
            tumor = (label == 1)
        elif task_id == 6:
            organ = (label == 1)
            tumor = None
        else:
            print("Error, No such task!")
            return None

        shape = label.shape
        results_map = np.zeros((2, shape[0], shape[1], shape[2])).astype(np.float32)

        if organ is None:
            results_map[0, :, :, :] = results_map[0, :, :, :] - 1
        else:
            results_map[0, :, :, :] = np.where(organ, 1, 0)
        if tumor is None:
            results_map[1, :, :, :] = results_map[1, :, :, :] - 1
        else:
            results_map[1, :, :, :] = np.where(tumor, 1, 0)

        return results_map

    def _get_tumor_bbx(self, label, task_id):
        if task_id in [0, 1, 2, 3]:
            tumor = (label == 2)
        elif task_id in [4, 5]:
            tumor = (label == 1)
        else:
            tumor = None

        if tumor is None or not np.any(tumor):
            return None
        return list(np.where(tumor))

    def locate_bbx(self, label, scaler, bbx, tumor_bbx=None):

        scale_d = int(self.crop_d * scaler)
        scale_h = int(self.crop_h * scaler)
        scale_w = int(self.crop_w * scaler)

        img_h, img_w, img_d = label.shape
        # Prefer tumor-centered crops when tumor labels exist. This exposes the
        # rare positive tumor voxels much more often during short training runs.
        if tumor_bbx is not None and random.random() < self.tumor_crop_prob:
            boud_h, boud_w, boud_d = tumor_bbx
        else:
            boud_h, boud_w, boud_d = bbx
        margin = 32  # pixels

        bbx_h_min = boud_h.min()
        bbx_h_max = boud_h.max()
        bbx_w_min = boud_w.min()
        bbx_w_max = boud_w.max()
        bbx_d_min = boud_d.min()
        bbx_d_max = boud_d.max()
        if (bbx_h_max - bbx_h_min) <= scale_h:
            bbx_h_maxt = bbx_h_max + math.ceil((scale_h - (bbx_h_max - bbx_h_min)) / 2)
            bbx_h_mint = bbx_h_min - math.ceil((scale_h - (bbx_h_max - bbx_h_min)) / 2)
            if bbx_h_mint < 0:
                bbx_h_maxt -= bbx_h_mint
                bbx_h_mint = 0
            bbx_h_max = bbx_h_maxt
            bbx_h_min = bbx_h_mint
        if (bbx_w_max - bbx_w_min) <= scale_w:
            bbx_w_maxt = bbx_w_max + math.ceil((scale_w - (bbx_w_max - bbx_w_min)) / 2)
            bbx_w_mint = bbx_w_min - math.ceil((scale_w - (bbx_w_max - bbx_w_min)) / 2)
            if bbx_w_mint < 0:
                bbx_w_maxt -= bbx_w_mint
                bbx_w_mint = 0
            bbx_w_max = bbx_w_maxt
            bbx_w_min = bbx_w_mint
        if (bbx_d_max - bbx_d_min) <= scale_d:
            bbx_d_maxt = bbx_d_max + math.ceil((scale_d - (bbx_d_max - bbx_d_min)) / 2)
            bbx_d_mint = bbx_d_min - math.ceil((scale_d - (bbx_d_max - bbx_d_min)) / 2)
            if bbx_d_mint < 0:
                bbx_d_maxt -= bbx_d_mint
                bbx_d_mint = 0
            bbx_d_max = bbx_d_maxt
            bbx_d_min = bbx_d_mint
        bbx_h_min = np.max([bbx_h_min - margin, 0])
        bbx_h_max = np.min([bbx_h_max + margin, img_h])
        bbx_w_min = np.max([bbx_w_min - margin, 0])
        bbx_w_max = np.min([bbx_w_max + margin, img_w])
        bbx_d_min = np.max([bbx_d_min - margin, 0])
        bbx_d_max = np.min([bbx_d_max + margin, img_d])

        if random.random() < 0.8:
            d0 = random.randint(bbx_d_min, np.max([bbx_d_max - scale_d, bbx_d_min]))
            h0 = random.randint(bbx_h_min, np.max([bbx_h_max - scale_h, bbx_h_min]))
            w0 = random.randint(bbx_w_min, np.max([bbx_w_max - scale_w, bbx_w_min]))
        else:
            d0 = random.randint(0, img_d - scale_d)
            h0 = random.randint(0, img_h - scale_h)
            w0 = random.randint(0, img_w - scale_w)

        # Keep crop starts within valid bounds so all patches have consistent size.
        d0 = int(np.clip(d0, 0, max(img_d - scale_d, 0)))
        h0 = int(np.clip(h0, 0, max(img_h - scale_h, 0)))
        w0 = int(np.clip(w0, 0, max(img_w - scale_w, 0)))
        d1 = d0 + scale_d
        h1 = h0 + scale_h
        w1 = w0 + scale_w
        return [h0, h1, w0, w1, d0, d1]

    def pad_image(self, img, target_size):
        """Pad an image up to the target size."""
        rows_missing = math.ceil(target_size[0] - img.shape[0])
        cols_missing = math.ceil(target_size[1] - img.shape[1])
        dept_missing = math.ceil(target_size[2] - img.shape[2])
        if rows_missing < 0:
            rows_missing = 0
        if cols_missing < 0:
            cols_missing = 0
        if dept_missing < 0:
            dept_missing = 0

        padded_img = np.pad(img, ((0, rows_missing), (0, cols_missing), (0, dept_missing)), 'constant')
        return padded_img

    def __getitem__(self, index):
        datafiles = self.files[index % len(self.files)]
        # read nii file
        imageNII = nib.load(datafiles["image"])
        labelNII = nib.load(datafiles["label"])
        image = _nii_to_numpy(imageNII)
        label = _nii_to_numpy(labelNII)
        name = datafiles["name"]
        task_id = datafiles["task_id"]

        if self.scale and np.random.uniform() < 0.2:
            scaler = np.random.uniform(0.7, 1.4)
        else:
            scaler = 1

        image = self.pad_image(image, [self.crop_h * scaler, self.crop_w * scaler, self.crop_d * scaler])
        label = self.pad_image(label, [self.crop_h * scaler, self.crop_w * scaler, self.crop_d * scaler])

        # print(datafiles["label"])
        [h0, h1, w0, w1, d0, d1] = self.locate_bbx(
            label, scaler, datafiles["bbx"], datafiles.get("tumor_bbx")
        )
        image_full = image
        label_full = label

        # Final safety clamp for crop bounds.
        img_h, img_w, img_d = label.shape
        h0 = int(np.clip(h0, 0, max(img_h - 1, 0)))
        w0 = int(np.clip(w0, 0, max(img_w - 1, 0)))
        d0 = int(np.clip(d0, 0, max(img_d - 1, 0)))
        h1 = int(np.clip(h1, h0 + 1, img_h))
        w1 = int(np.clip(w1, w0 + 1, img_w))
        d1 = int(np.clip(d1, d0 + 1, img_d))

        image = image[h0: h1, w0: w1, d0: d1]
        label = label[h0: h1, w0: w1, d0: d1]

        # Rare edge case: if random crop still collapses due corrupted metadata,
        # fall back to a centered non-empty crop before resizing.
        if image.shape[0] == 0 or image.shape[1] == 0 or image.shape[2] == 0:
            target_h = min(int(max(1, round(self.crop_h * scaler))), img_h)
            target_w = min(int(max(1, round(self.crop_w * scaler))), img_w)
            target_d = min(int(max(1, round(self.crop_d * scaler))), img_d)
            ch0 = max((img_h - target_h) // 2, 0)
            cw0 = max((img_w - target_w) // 2, 0)
            cd0 = max((img_d - target_d) // 2, 0)
            ch1 = ch0 + target_h
            cw1 = cw0 + target_w
            cd1 = cd0 + target_d
            image = image_full[ch0:ch1, cw0:cw1, cd0:cd1]
            label = label_full[ch0:ch1, cw0:cw1, cd0:cd1]
            print("Warning: fallback center crop for sample {}, task {}".format(name, task_id))

        image = self.truncate(image, task_id)
        label = self.id2trainId(label, task_id)

        image = image[np.newaxis, :]

        image = image.transpose((0, 3, 1, 2))  # Channel x Depth x H x W
        label = label.transpose((0, 3, 1, 2))  # Depth x H x W

        if self.is_mirror:
            if np.random.rand(1) <= 0.5:  # flip W
                image = image[:, :, :, ::-1]
                label = label[:, :, :, ::-1]
            if np.random.rand(1) <= 0.5:
                image = image[:, :, ::-1, :]
                label = label[:, :, ::-1, :]
            if np.random.rand(1) <= 0.5:
                image = image[:, ::-1, :, :]
                label = label[:, ::-1, :, :]

        # Defensive resize: even with scaler==1, near-boundary crops can be smaller
        # if annotations are close to image edges.
        if scaler != 1 or image.shape[1:] != (self.crop_d, self.crop_h, self.crop_w):
            image = resize(image, (1, self.crop_d, self.crop_h, self.crop_w), order=1, mode='constant', cval=0,
                           clip=True, preserve_range=True)
            label = resize(label, (2, self.crop_d, self.crop_h, self.crop_w), order=0, mode='edge', cval=0, clip=True,
                           preserve_range=True)

        image = image.astype(np.float32)
        label = label.astype(np.float32)

        return image.copy(), label.copy(), name, task_id

class MOTSValDataSet(data.Dataset):
    def __init__(self, root, list_path, max_iters=None, crop_size=(64, 256, 256), mean=(128, 128, 128), scale=False,
                 mirror=False, ignore_label=255):
        self.root = root
        self.list_path = list_path
        self.crop_d, self.crop_h, self.crop_w = crop_size
        self.scale = scale
        self.ignore_label = ignore_label
        self.mean = mean
        self.is_mirror = mirror
        self.img_ids = [i_id.strip().split() for i_id in open(self.root + self.list_path)]
        self.repeat = 1
        if max_iters is not None:
            self.repeat = int(np.ceil(float(max_iters) / len(self.img_ids)))
        self.files = []
        spacing = {
            0: [0.8, 0.8, 1.5],
            1: [0.8, 0.8, 1.5],
            2: [0.8, 0.8, 1.5],
            3: [0.8, 0.8, 1.5],
            4: [0.8, 0.8, 1.5],
            5: [0.8, 0.8, 1.5],
            6: [0.8, 0.8, 1.5],
        }

        for item in self.img_ids:
            image_path, label_path = item
            task_id = int(image_path[16 + 5])
            if task_id != 1:
                name = osp.splitext(osp.basename(label_path))[0]
            else:
                name = label_path[31 + 5:41 + 5]
            img_file = osp.join(self.root, image_path)
            label_file = osp.join(self.root, label_path)
            self.files.append({
                "image": img_file,
                "label": label_file,
                "name": name,
                "task_id": task_id,
                "spacing": spacing[task_id]
            })
        if self.repeat == 1:
            print('{} images are loaded!'.format(len(self.img_ids)))
        else:
            print('{} unique images are loaded! repeat={} (effective {} samples)'.format(
                len(self.img_ids), self.repeat, len(self.img_ids) * self.repeat))

    def __len__(self):
        return len(self.files) * self.repeat

    def truncate(self, CT, task_id):
        min_HU = -325
        max_HU = 325
        subtract = 0
        divide = 325.
        
        # truncate
        CT[np.where(CT <= min_HU)] = min_HU
        CT[np.where(CT >= max_HU)] = max_HU
        CT = CT - subtract
        CT = CT / divide
        return CT

    def id2trainId(self, label, task_id):
        if task_id == 0 or task_id == 1 or task_id == 3:
            organ = (label >= 1)
            tumor = (label == 2)
        elif task_id == 2:
            organ = (label == 1)
            tumor = (label == 2)
        elif task_id == 4 or task_id == 5:
            organ = None
            tumor = (label == 1)
        elif task_id == 6:
            organ = (label == 1)
            tumor = None
        else:
            print("Error, No such task!")
            return None

        shape = label.shape
        results_map = np.zeros((2, shape[0], shape[1], shape[2])).astype(np.float32)

        if organ is None:
            results_map[0, :, :, :] = results_map[0, :, :, :] - 1
        else:
            results_map[0, :, :, :] = np.where(organ, 1, 0)
        if tumor is None:
            results_map[1, :, :, :] = results_map[1, :, :, :] - 1
        else:
            results_map[1, :, :, :] = np.where(tumor, 1, 0)

        return results_map

    def locate_bbx(self, label, scaler):

        scale_d = int(self.crop_d * scaler)
        scale_h = int(self.crop_h * scaler)
        scale_w = int(self.crop_w * scaler)

        img_h, img_w, img_d = label.shape
        boud_h, boud_w, boud_d = np.where(label >= 1)
        margin = 32  # pixels
        bbx_h_min = boud_h.min()
        bbx_h_max = boud_h.max()
        bbx_w_min = boud_w.min()
        bbx_w_max = boud_w.max()
        bbx_d_min = boud_d.min()
        bbx_d_max = boud_d.max()
        if (bbx_h_max - bbx_h_min) <= scale_h:
            bbx_h_maxt = bbx_h_max + (scale_h - (bbx_h_max - bbx_h_min)) // 2
            bbx_h_mint = bbx_h_min - (scale_h - (bbx_h_max - bbx_h_min)) // 2
            bbx_h_max = bbx_h_maxt
            bbx_h_min = bbx_h_mint
        if (bbx_w_max - bbx_w_min) <= scale_w:
            bbx_w_maxt = bbx_w_max + (scale_w - (bbx_w_max - bbx_w_min)) // 2
            bbx_w_mint = bbx_w_min - (scale_w - (bbx_w_max - bbx_w_min)) // 2
            bbx_w_max = bbx_w_maxt
            bbx_w_min = bbx_w_mint
        if (bbx_d_max - bbx_d_min) <= scale_d:
            bbx_d_maxt = bbx_d_max + (scale_d - (bbx_d_max - bbx_d_min)) // 2
            bbx_d_mint = bbx_d_min - (scale_d - (bbx_d_max - bbx_d_min)) // 2
            bbx_d_max = bbx_d_maxt
            bbx_d_min = bbx_d_mint
        bbx_h_min = np.max([bbx_h_min - margin, 0])
        bbx_h_max = np.min([bbx_h_max + margin, img_h])
        bbx_w_min = np.max([bbx_w_min - margin, 0])
        bbx_w_max = np.min([bbx_w_max + margin, img_w])
        bbx_d_min = np.max([bbx_d_min - margin, 0])
        bbx_d_max = np.min([bbx_d_max + margin, img_d])

        if random.random() < 0.8:
            d0 = random.randint(bbx_d_min, bbx_d_max - scale_d)
            h0 = random.randint(bbx_h_min, bbx_h_max - scale_h)
            w0 = random.randint(bbx_w_min, bbx_w_max - scale_w)
        else:
            d0 = random.randint(0, img_d - scale_d)
            h0 = random.randint(0, img_h - scale_h)
            w0 = random.randint(0, img_w - scale_w)
        d1 = d0 + scale_d
        h1 = h0 + scale_h
        w1 = w0 + scale_w
        return [h0, h1, w0, w1, d0, d1]

    def pad_image(self, img, target_size):
        """Pad an image up to the target size."""
        rows_missing = math.ceil(target_size[0] - img.shape[0])
        cols_missing = math.ceil(target_size[1] - img.shape[1])
        dept_missing = math.ceil(target_size[2] - img.shape[2])
        if rows_missing < 0:
            rows_missing = 0
        if cols_missing < 0:
            cols_missing = 0
        if dept_missing < 0:
            dept_missing = 0

        padded_img = np.pad(img, ((0, rows_missing), (0, cols_missing), (0, dept_missing)), 'constant')
        return padded_img

    def __getitem__(self, index):
        datafiles = self.files[index % len(self.files)]
        # read nii file
        imageNII = nib.load(datafiles["image"])
        labelNII = nib.load(datafiles["label"])
        image = _nii_to_numpy(imageNII)
        label = _nii_to_numpy(labelNII)
        name = datafiles["name"]
        task_id = datafiles["task_id"]

        image = self.pad_image(image, [self.crop_h, self.crop_w, self.crop_d])
        label = self.pad_image(label, [self.crop_h, self.crop_w, self.crop_d])

        image = self.truncate(image, task_id)
        label = self.id2trainId(label, task_id)

        image = image[np.newaxis, :]

        image = image.transpose((0, 3, 1, 2))  # Channel x Depth x H x W
        label = label.transpose((0, 3, 1, 2))  # Depth x H x W

        image = image.astype(np.float32)
        label = label.astype(np.float32)

        return image.copy(), label.copy(), name, task_id, labelNII.affine

def get_train_transform():
    tr_transforms = []

    tr_transforms.append(GaussianNoiseTransform(p_per_sample=0.1, data_key="image"))
    tr_transforms.append(
        GaussianBlurTransform(blur_sigma=(0.5, 1.), different_sigma_per_channel=True, p_per_channel=0.5,
                              p_per_sample=0.2, data_key="image"))
    tr_transforms.append(BrightnessMultiplicativeTransform((0.75, 1.25), p_per_sample=0.15, data_key="image"))
    tr_transforms.append(BrightnessTransform(0.0, 0.1, True, p_per_sample=0.15, p_per_channel=0.5, data_key="image"))
    tr_transforms.append(ContrastAugmentationTransform(p_per_sample=0.15, data_key="image"))
    tr_transforms.append(
        SimulateLowResolutionTransform(zoom_range=(0.5, 1), per_channel=True, p_per_channel=0.5, order_downsample=0,
                                       order_upsample=3, p_per_sample=0.25,
                                       ignore_axes=None, data_key="image"))
    tr_transforms.append(GammaTransform(gamma_range=(0.7, 1.5), invert_image=False, per_channel=True, retain_stats=True,
                                        p_per_sample=0.15, data_key="image"))

    # now we compose these transforms together
    tr_transforms = Compose(tr_transforms)
    return tr_transforms

def my_collate(batch):
    image, label, name, task_id = zip(*batch)
    image = np.stack(image, 0)
    label = np.stack(label, 0)
    name = np.stack(name, 0)
    task_id = np.stack(task_id, 0)
    data_dict = {'image': image, 'label': label, 'name': name, 'task_id': task_id}
    tr_transforms = get_train_transform()
    data_dict = tr_transforms(**data_dict)
    return data_dict
