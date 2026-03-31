# Most of this code is copied from https://code.fbi.h-da.de/hda10196/face-image-quality-toolkit and does not belong to me

import os

import fiqat
import CVLface.cvlface as cvlface
from pathlib import Path, PosixPath
from typing import Iterable, Optional
import csv
import sqlite3

def create_storage(path):
    storage = fiqat.StorageSqlite()
    storage.open(path)
    return storage

def _restore_loaded_data_to_image_dict(loaded_data: dict, image_dict: dict, input_image_dir: Path):
    """Restore data loaded from storage to the corresponding image_dict:"""
    for key in ['quality_scores', 'feature_vector']:
        if key in loaded_data:
            image_dict[key] = loaded_data[key]
    if 'subject' in loaded_data:
        assert image_dict['subject'] == loaded_data['subject'], (
            'Subject changed from loaded data',
            ('new', image_dict['subject']),
            ('loaded', loaded_data['subject']),
        )
    if 'face_detector_output' in loaded_data:
        face_detector_output = loaded_data['face_detector_output']
        face_detector_output['input_image'] = input_image_dir / face_detector_output['input_image']
        image_dict['face_detector_output'] = face_detector_output
        if 'primary_face_estimate.index' in loaded_data:
            image_dict['primary_face_estimate'] = fiqat.PrimaryFaceEstimate(loaded_data['face_detector_output'],
                                                                      loaded_data['primary_face_estimate.index'])

def _process(image_dicts: Iterable, method_id_str: str, image_dict_key: str, output_key_path: Optional[tuple],
             **kwargs) -> Iterable:
    """This helper generator function will call the toolkit's main API via the general fiqat.process function,
    but only for the image_dicts that still need to be processed.
    """
    remaining_image_dicts = [
        image_dict for image_dict in image_dicts if not _is_output_already_computed(image_dict, output_key_path)
    ]
    input_items = [image_dict[image_dict_key] for image_dict in remaining_image_dicts]
    if len(input_items) == 0:
        return []
    else:
        return zip(remaining_image_dicts, fiqat.process(method_id_str, input_items, **kwargs))

def _is_output_already_computed(data: dict, output_key_path: Optional[tuple]) -> bool:
    """Checks whether `data` already contains a previously computed value under the `output_key_path`."""
    if output_key_path is None:
        return False
    for key_part in output_key_path:
        if key_part in data:
            data = data[key_part]
        else:
            return False
    return True

def update_image_dict(storage: fiqat.StorageBase, image_dict: dict):
    """This helper function will update the intermediate data storage with new image_dict data."""
    item_key = str(PosixPath(image_dict['path']))

    # Only store the data that needs to be stored:
    data_to_be_stored = {}
    for key in ['subject', 'quality_scores', 'feature_vector']:
        if key in image_dict:
            data_to_be_stored[key] = image_dict[key]
    if 'face_detector_output' in image_dict:
        face_detector_output = data_to_be_stored['face_detector_output'] = image_dict['face_detector_output']
        fdo_input_image = face_detector_output['input_image']
        face_detector_output['input_image'] = item_key
    if 'primary_face_estimate' in image_dict:
        data_to_be_stored['primary_face_estimate.index'] = image_dict['primary_face_estimate'].index

    storage.update_item('image_dicts', item_key, data_to_be_stored)

    if 'face_detector_output' in image_dict:
        face_detector_output['input_image'] = fdo_input_image

def process_dataset_for_storage(input_dir, output_file, temp_dir):
    storage = create_storage(output_file)
    input_image_dir = Path(input_dir)

    # Gather input image paths:
    input_image_paths = [
        path for path in fiqat.term.tqdm(input_image_dir.rglob('*'), desc='Gather potential input image paths')
        if path.is_file() and (path.suffix.lower() in [".png", ".jpg", ".webp", ".avif"])
    ]
    print(fiqat.term.colored('Found input image paths:', 'cyan'), len(input_image_paths))

    input_image_paths.sort()

    if len(input_image_paths) == 0:
        fiqat.term.cprint('No input images found, aborting program.', 'red')
        return

    prep_image_dir = Path(temp_dir) / 'prep_images'

    image_dicts = [{
        'subject': input_path.parent.name,
        'path': input_path.relative_to(input_image_dir),
    } for input_path in input_image_paths]

    # Restore the full input image paths for the image_dicts:
    for image_dict in image_dicts:
        full_input_path = image_dict['full_input_path'] = input_image_dir / image_dict['path']
        if 'face_detector_output' in image_dict:
            fdo_input_image = image_dict['face_detector_output']['input_image']
            assert fdo_input_image == full_input_path, (fdo_input_image, full_input_path)

    # Detect faces in the input images
    for image_dict, face_detector_output in _process(image_dicts, 'fd/scrfd', 'full_input_path',
                                                     ('face_detector_output',)):
        image_dict['face_detector_output'] = face_detector_output
        update_image_dict(storage, image_dict)
    storage.save()

    # Select a primary face for each image's face detector output:
    for image_dict, primary_face_estimate in _process(image_dicts, 'pfe/sccpfe', 'face_detector_output',
                                                      ('primary_face_estimate',)):
        image_dict['primary_face_estimate'] = primary_face_estimate
        update_image_dict(storage, image_dict)
    storage.save()

    # Filter out image_dicts for which no (primary) face was detected:
    image_dicts = [image_dict for image_dict in image_dicts if image_dict['primary_face_estimate'].index is not None]

    # Check for existing preprocessed images:
    for image_dict in image_dicts:
        image_dict['prep_image'] = (prep_image_dir / image_dict['path']).with_suffix('.png')
        if image_dict['prep_image'].exists():
            image_dict['prep_image_exists'] = True
        elif 'prep_image_exists' in image_dict:
            del image_dict['prep_image_exists']

    # Preprocess images:
    for image_dict, prep_image in _process(
            image_dicts, 'prep/simt', 'primary_face_estimate', ('prep_image_exists',), image_size=(112, 112)):
        fiqat.save_image(image_dict['prep_image'], prep_image)
        image_dict['prep_image_exists'] = True

    # Compute face recognition feature vectors:
    remaining_image_dicts = [
        image_dict for image_dict in image_dicts if not _is_output_already_computed(image_dict, 'feature_vector')
    ]
    input_items = [(image_dict['prep_image'], image_dict['primary_face_estimate'], image_dict) for image_dict in remaining_image_dicts]

    cvlface_fr = cvlface.CvlfaceFrAdapter()

    for img_path, pfe, image_dict in input_items:
        fr_feature_vector = cvlface_fr.extract_feature_vector(
            primary_face_estimate=pfe,
            prep_image_path=img_path,
        )
        image_dict['feature_vector'] = fr_feature_vector
        update_image_dict(storage, image_dict)
    storage.save()

    storage.close()

def load_storage(input_dir_images, input_file_storage):
    storage = create_storage(input_file_storage)
    input_image_dir = Path(input_dir_images)

    # Gather input image paths:
    input_image_paths = [
        path for path in fiqat.term.tqdm(input_image_dir.rglob('*'), desc='Gather potential input image paths')
        if path.is_file() and (path.suffix.lower() in [".png", ".jpg", ".webp", ".avif"])
    ]
    print(fiqat.term.colored('Found input image paths:', 'cyan'), len(input_image_paths))

    input_image_paths.sort()

    if len(input_image_paths) == 0:
        fiqat.term.cprint('No input images found, aborting program.', 'red')

    image_dicts = [{
        'subject': input_path.parent.name,
        'path': input_path.relative_to(input_image_dir),
    } for input_path in input_image_paths]

    image_dicts_by_key = {image_dict['path']: image_dict for image_dict in image_dicts}
    for loaded_key, loaded_data in fiqat.term.tqdm(storage.load_items('image_dicts'),
                                                   desc='Load already computed data'):
        # Only restore loaded data if there is a image_dict for the matching Path key:
        image_dict_key = Path(loaded_key)
        image_dict = image_dicts_by_key.get(image_dict_key, None)
        if image_dict is not None:
            _restore_loaded_data_to_image_dict(loaded_data, image_dict, input_image_dir)

    # Restore the full input image paths for the image_dicts:
    for image_dict in image_dicts:
        full_input_path = image_dict['full_input_path'] = input_image_dir / image_dict['path']
        if 'face_detector_output' in image_dict:
            fdo_input_image = image_dict['face_detector_output']['input_image']
            assert fdo_input_image == full_input_path, (fdo_input_image, full_input_path)

    return image_dicts

# Stores an array as a .csv file under the given filename
def store_array_as_csv(array, output_path):
    dir_path = os.path.dirname(output_path)
    os.makedirs(dir_path, exist_ok=True)

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        for value in array:
            writer.writerow([value])

def to_float(value):
    try:
        return float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return None

# Stores all values of the first column of a .csv file as a database (handy for evaluation via SQL)
def csv2sqlite(input_path, output_path):
    data_to_write = []

    # Read .csv file
    with open(input_path, "r", newline="", encoding="utf-8") as f1:
        reader = csv.reader(f1)
        for row in reader:
            # create an array with all values of the first column
            if row:
                score = to_float(str(row[0]))
                if score is not None:
                    data_to_write.append(score)

    dir_path = os.path.dirname(output_path)
    os.makedirs(dir_path, exist_ok=True)

    conn = sqlite3.connect(output_path)
    cursor = conn.cursor()

    # Create table
    cursor.execute("""CREATE TABLE IF NOT EXISTS measured( id INTEGER PRIMARY KEY AUTOINCREMENT, val REAL ) """)

    # Write the array into the database
    cursor.executemany(
        "INSERT INTO measured (val) VALUES (?)",
        [(w,) for w in data_to_write]
    )

    conn.commit()
    conn.close()
