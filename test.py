
import nibabel as nib
import numpy as np
from pathlib import Path

# غيّر المسار حسب مكان ملفاتك
ct_dir = Path("data/label_192")

files = sorted(ct_dir.glob("*.nii.gz"))

img = nib.load(str(files[0]))

print("File:", files[0].name)
print("Shape:", img.shape)
print("Data type:", img.get_data_dtype())
print("Affine:\n", img.affine)

print("Slope:", img.header["scl_slope"])
print("Intercept:", img.header["scl_inter"])

volume = img.get_fdata()

print("\nIntensity Statistics")
print("Min:", np.min(volume))
print("Max:", np.max(volume))
print("Mean:", np.mean(volume))
print("Std:", np.std(volume))
print("Percentiles:", np.percentile(
    volume, [0, 1, 5, 25, 50, 75, 95, 99, 100]
))
