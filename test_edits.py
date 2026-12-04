import sys
sys.path.insert(0, '/Volumes/Work/CULL&EDIT/backend')
import os
import numpy as np
from app.delivery.service import deliver_job
from app.ingest.job_model import Job, Frame, WBAsShot
import tempfile
import cv2

def make_backlit():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[150:350, 250:350] = [38, 30, 25]
    img[50:150, 200:400] = [217, 210, 200]
    return img

def make_well_exposed():
    return np.ones((480, 640, 3), dtype=np.uint8) * 115

def make_flat():
    return np.ones((480, 640, 3), dtype=np.uint8) * 140

def make_dark():
    return np.ones((480, 640, 3), dtype=np.uint8) * 40

def make_contrast():
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img[:, :320] = [20, 15, 10]
    img[:, 320:] = [220, 210, 200]
    return img

def test_image(name, img_fn):
    j = Job(id='test', source_folder='x')
    f = Frame(raw_path='test.jpg', basename='test')
    f.wb = WBAsShot(temp_from_raw=5500.0, tint_from_raw=0.0)
    f.cluster_id = 0
    j.frames.append(f)

    tmp = tempfile.mkdtemp()
    img = img_fn()
    cv2.imwrite(os.path.join(tmp, 'test.jpg'), img)
    f.preview_path = os.path.join(tmp, 'test.jpg')
    j.state = 1
    from app.delivery.service import deliver_job
    result = deliver_job(j, options={'write_catalog': False})
    for f in result.frames:
        d = f.develop
        print(f"{name:15s} S={d.get('shadows'):+6.1f} B={d.get('blacks'):+6.1f} H={d.get('highlights'):+6.1f} W={d.get('whites'):+6.1f} Exp={d.get('exposure'):+6.2f} T={d.get('temperature'):+7.1f} Tn={d.get('tint'):+5.2f}")

import tempfile
import cv2
import os

test_image('Backlit', make_backlit)
test_image('Well exposed', make_well_exposed)
test_image('Flat/hazy', make_flat)
test_image('Dark overall', make_dark)
test_image('High contrast', make_contrast)