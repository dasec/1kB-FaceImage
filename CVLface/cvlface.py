"""
Adapter for the CVLface model from
<https://github.com/mk-minchul/CVLface?tab=readme-ov-file#-state-of-the-art-performance>
with
- "Arch: ViT KPRPE"
- "Loss: AdaFace"
- (Training) "Dataset: WebFace12M"
linked at/provided via
<https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m>.

The corresponding face detector / facial landmark detector / alignment model at
<https://huggingface.co/minchul/cvlface_DFA_mobilenet>
is not required by the CvlfaceFrAdapterMode.PURE_FIQAT_PREP
(which is currently the only mode included here).

Please take a look at the linked sites regarding the corresponding papers and license information.

The Python package dependencies (in addition to the FIQAT setup)
can be installed via the cvlface_requirements.txt file,
but the same requirement specifications are already included
in the current fiqat_ts_pa_ext pyproject.toml as well
(regarding e.g. "pip install --editable .").

The model files will be downloaded automatically via the
  huggingface_download
function, but the destination path has to be specified via either
- the CvlfaceFrAdapter cvlface_dir __init__ parameter,
- or by adding a corresponding entry to the FIQAT .toml configuration file, e.g.:
  [cvlface]
  models = "my/local/cvlface/model/directory/path"
"""

# - # Standard imports:
from typing import Optional
from pathlib import Path
from enum import IntEnum
import os
import sys

# - # External imports:
import numpy as np
from transformers import AutoModel
from huggingface_hub import hf_hub_download
import torch
from torchvision.transforms import Compose, ToTensor, Normalize
from PIL import Image
import cv2

# - # Local imports:
# None

# - # Toolkit imports:
import fiqat
import fiqat.methods.prep.simt.face_align


def huggingface_download(repo_id: str, path: Path, huggingface_token=None):
  """Slightly modified copy of example code from:
  https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m/blob/daefd5012d369588bd214fbaf4cc6b1d286e7066/README.md

  The presumably relevant/applicable CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  path.mkdir(parents=True, exist_ok=True)
  files_path = path / 'files.txt'
  if not files_path.exists():
    hf_hub_download(repo_id, 'files.txt', token=huggingface_token, local_dir=path)
  filenames = files_path.read_text(encoding='utf-8').split('\n')
  filenames = [filename for filename in filenames if filename]
  filenames = set(filenames + ['config.json', 'wrapper.py', 'model.safetensors'])
  for filename in filenames:
    full_path = path / filename
    if not full_path.exists():
      hf_hub_download(repo_id, filename, token=huggingface_token, local_dir=path)


def load_model_from_local_path(path: Path):
  """Slightly modified copy of example code from:
  https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m/blob/daefd5012d369588bd214fbaf4cc6b1d286e7066/README.md

  The presumably relevant/applicable CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  path = Path(path).absolute()
  assert path.is_dir(), path
  path = str(path)
  cwd = Path.cwd()
  os.chdir(path)
  sys.path.insert(0, path)
  model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True)
  os.chdir(cwd)
  sys.path.pop(0)
  return model


def load_model_by_repo_id(repo_id, save_path, huggingface_token=None):
  """Slightly modified copy of example code from:
  https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m/blob/daefd5012d369588bd214fbaf4cc6b1d286e7066/README.md

  The presumably relevant/applicable CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  huggingface_download(repo_id, save_path, huggingface_token)
  return load_model_from_local_path(save_path)


class CvlfaceFrAdapterMode(IntEnum):
  PURE_FIQAT_PREP = 0
  """Expect FIQAT image preprocessing (as for e.g. ArcFace),
  and reuse the corresponding detected landmarks for the feature extraction landmark input.

  I.e. this mode will not run the CVLface face/landmark detection model
  (and thus also does not need to download that model).
  """


class CvlfaceFrAdapter:

  def __init__(
      self,
      mode: CvlfaceFrAdapterMode = CvlfaceFrAdapterMode.PURE_FIQAT_PREP,
      cvlface_dir: Optional[Path] = None,
      huggingface_token: Optional[str] = None,
      debug_dir: Optional[Path] = None,
      overwrite_debug_output: bool = False,
  ):
    if huggingface_token is None:
      fiqat_config_data = fiqat.config.get_config_data()
      huggingface_token = fiqat_config_data.get('cvlface', {}).get('huggingface_token', None)
    if cvlface_dir is None:
      fiqat_config_data = fiqat.config.get_config_data()
      cvlface_dir = fiqat_config_data.get('cvlface', {}).get('models', None)
    assert cvlface_dir is not None, 'cvlface_dir is required for model storage'
    self.mode = mode
    self.huggingface_token = huggingface_token
    self.cvlface_dir = Path(cvlface_dir)
    self.debug_dir = debug_dir
    self.overwrite_debug_output = overwrite_debug_output
    self.fr_feature_extrator_model = None

  def load_fr_feature_extractor_model(self):
    if self.fr_feature_extrator_model is None:
      repo_id = 'minchul/cvlface_adaface_vit_base_kprpe_webface12m'
      model_path = self.cvlface_dir / repo_id
      self.fr_feature_extrator_model = load_model_by_repo_id(repo_id, model_path, self.huggingface_token)

  def extract_feature_vector(
      self,
      prep_image_path: Path,
      primary_face_estimate: fiqat.PrimaryFaceEstimate,
      debug_output_name: Optional[str] = None,
  ) -> np.ndarray:
    if (self.debug_dir is not None) and (debug_output_name is None):
      debug_output_name = prep_image_path.stem
    # - # Load the preprocessed image:
    trans = Compose([ToTensor(), Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])])
    pil_image = Image.open(prep_image_path)
    image_tensor = trans(pil_image).unsqueeze(0)
    # - # Adjust FIQAT landmarks:
    side_length = 112
    assert image_tensor.shape == (1, 3, side_length, side_length), image_tensor.shape
    detected_face: fiqat.DetectedFace = primary_face_estimate.face_detector_output['detected_faces'][
        primary_face_estimate.index]
    fiqat_landmarks_np = np.array(detected_face['landmarks'])
    min_transformation_matrix, _ = fiqat.methods.prep.simt.face_align.estimate_norm(
        fiqat_landmarks_np,
        image_size=image_tensor.shape[2:],
        mode='arcface',
    )
    fiqat_landmarks_np = np.array(
        [[landmark_point.x, landmark_point.y, 1] for landmark_point in detected_face['landmarks']])
    fiqat_landmarks_np = np.matmul(fiqat_landmarks_np, min_transformation_matrix.T)
    fiqat_landmarks_np /= side_length
    fiqat_landmarks = torch.tensor(fiqat_landmarks_np, dtype=torch.float32).unsqueeze(0)
    fr_input_image, keypoints = image_tensor, fiqat_landmarks
    # - # Save "debug" output:
    if self.debug_dir is not None:
      debug_output_path = self.debug_dir / f'{str(self.mode)}->fiqat_landmarks' / f'{debug_output_name}.png'
      if self.overwrite_debug_output or not debug_output_path.exists():
        debug_output_path.parent.mkdir(parents=True, exist_ok=True)
        visualize(fr_input_image, keypoints).save(debug_output_path)
    # - # Run the FR feature extractor model:
    self.load_fr_feature_extractor_model()
    fr_feature_vector_tensor: torch.Tensor = self.fr_feature_extrator_model(fr_input_image, keypoints)
    fr_feature_vector: np.ndarray = fr_feature_vector_tensor[0].detach().numpy()
    assert fr_feature_vector.shape == (512,), fr_feature_vector.shape
    return fr_feature_vector


def concat_pil(list_of_pil, axis=1):
  """Slightly modified copy of code from:
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/cvlface/general_utils/img_utils.py#L151

  CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  width, height = list_of_pil[0].size
  if axis == 0:
    new_image = Image.new('RGB', (width, height * len(list_of_pil)))
    for i, image in enumerate(list_of_pil):
      new_image.paste(image, (0, i * height))
  elif axis == 1:
    new_image = Image.new('RGB', (width * len(list_of_pil), height))
    for i, image in enumerate(list_of_pil):
      new_image.paste(image, (i * width, 0))
  else:
    raise NotImplementedError
  return new_image


def tensor_to_numpy(tensor):
  """From:
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/cvlface/general_utils/img_utils.py#L185

  CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  # -1 to 1 tensor to 0-255
  arr = tensor.numpy().transpose(1, 2, 0)
  return (arr * 0.5 + 0.5) * 255


def draw_ldmk(img, ldmk):
  """Slightly modified copy of code from:
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/cvlface/general_utils/img_utils.py#L214

  CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  if ldmk is None:
    return img
  # NOTE [0] Image-left eye (green), [1] Image-right eye (red), [2] Tip of the nose (blue),
  #      [3] Image-left mouth corner (yellow), [4] Image-right mouth corner (cyan).
  colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)]  # , (255, 0, 255)]
  img = img.copy()
  for i in range(5):
    color = colors[i]
    cv2.circle(img, (int(ldmk[i * 2] * img.shape[1]), int(ldmk[i * 2 + 1] * img.shape[0])), 1, color, 4)
  return img


def visualize(tensor, ldmks=None):
  """From:
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/cvlface/general_utils/img_utils.py#L226

  CVLface repository license (MIT):
  https://github.com/mk-minchul/CVLface/blob/308142aa50adf2e187711354f7524635d3414f1e/LICENSE
  """
  assert tensor.ndim == 4
  images = [tensor_to_numpy(image_tensor) for image_tensor in tensor]
  if ldmks is not None:
    images = [draw_ldmk(images[j], ldmks[j].ravel()) for j in range(len(images))]
  pil_images = [Image.fromarray(im.astype('uint8')) for im in images]
  return concat_pil(pil_images)
