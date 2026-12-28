import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import convex_hull_image

ROOT = "bhsd/label_192"


def load_hu(name):
    hu = nib.load(f"{ROOT}/images/{name}").get_fdata(dtype=np.float32)
    if name.startswith("ID_a429fd9a"):
        hu[hu >= 4095] = -1024                      # padding stored as 4095
    return np.clip(hu, -1024, 3071)


def load_mask(name):
    return np.asanyarray(nib.load(f"{ROOT}/ground truths/{name}").dataobj) > 0


def largest(binary):
    lab, n = ndi.label(binary)
    if n == 0:
        return binary
    return lab == np.bincount(lab.ravel())[1:].argmax() + 1


def brain_mask(hu):
    out = np.zeros(hu.shape, dtype=bool)
    for k in range(hu.shape[2]):
        s = hu[:, :, k]
        # 1) keep the head only (removes the table and head holder)
        head = largest(ndi.binary_opening(s > -200, iterations=2))
        bone = (s > 200) & head
        if bone.sum() < 200:
            continue
        # 2) inside the outline of the skull (also bridges surgical openings)
        inside = convex_hull_image(bone) & ~bone
        # 3) soft tissue and fluid inside it
        soft = ndi.binary_opening(inside & (s > -10) & (s < 100), iterations=2)
        lab, n = ndi.label(soft)
        if n:
            size = np.bincount(lab.ravel())
            size[0] = 0
            soft = np.isin(lab, np.flatnonzero(size >= 0.05 * size.max()))
            soft = ndi.binary_dilation(soft, iterations=2) & inside & (s < 100) & (s > -10)
        out[:, :, k] = ndi.binary_fill_holes(soft) & ~bone
    return out
