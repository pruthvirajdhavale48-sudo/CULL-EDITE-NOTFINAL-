import sys
sys.path.insert(0, '/Volumes/Work/CULL&EDIT/backend')
import os
import numpy as np
from app.tone import auto_tone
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
    tmp = tempfile.mkdtemp()
    img = img_fn()
    cv2.imwrite(os.path.join(tmp, 'test.jpg'), img)
    from app.tone import auto_tone
    result = auto_tone(os.path.join(tmp, 'test.jpg'))
    print(f"{name:15s} H={result['highlights']:+6.1f} S={result['shadows']:+6.1f} W={result['whites']:+6.1f} B={result['blacks']:+6.1f} C={result['contrast']:+6.1f}")

import tempfile
import cv2
import os

test_image('Backlit', make_backlit)
test_image('Well exposed', make_well_exposed)
test_image('Flat/hazy', make_flat)
test_image('Dark overall', make_dark)
test_image('High contrast', make_contrast)