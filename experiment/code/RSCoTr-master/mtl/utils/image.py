import cv2
import os
import numpy as np

def imread(img_or_path, flag='color', channel_order='bgr'):
    """Read an image.

    Args:
        img_or_path (ndarray or str): Either a numpy array or str path.
        flag (str): Flags specifying the color type of a loaded image,
            candidates are 'color', 'grayscale' and 'unchanged'.
        channel_order (str): Order of channel, candidates are 'bgr' and 'rgb'.

    Returns:
        ndarray: Loaded image array.
    """
    if isinstance(img_or_path, np.ndarray):
        return img_or_path
    
    if not isinstance(img_or_path, str):
        raise TypeError(f'"img" must be a numpy array or a str path, '
                        f'but got {type(img_or_path)}')

    if not os.path.exists(img_or_path):
        raise FileNotFoundError(f'Image file not found: {img_or_path}')

    if flag == 'color':
        flag_val = cv2.IMREAD_COLOR
    elif flag == 'grayscale':
        flag_val = cv2.IMREAD_GRAYSCALE
    elif flag == 'unchanged':
        flag_val = cv2.IMREAD_UNCHANGED
    else:
        raise ValueError(f'flag must be "color", "grayscale" or "unchanged", '
                         f'but got {flag}')

    img = cv2.imread(img_or_path, flag_val)
    if channel_order == 'rgb':
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB, img)
    return img

def imwrite(img, file_path, params=None, auto_mkdir=True):
    """Write image to file.

    Args:
        img (ndarray): Image array to be written.
        file_path (str): Image file path.
        params (None or list): Same as opencv's :func:`imwrite` interface.
        auto_mkdir (bool): If the parent folder of `file_path` does not exist,
            whether to create it automatically.

    Returns:
        bool: Successful or not.
    """
    if auto_mkdir:
        dir_name = os.path.abspath(os.path.dirname(file_path))
        if dir_name != '':
            os.makedirs(dir_name, exist_ok=True)
            
    return cv2.imwrite(file_path, img, params)

def imresize(img, size, return_scale=False, interpolation='bilinear', out=None):
    """Resize image.

    Args:
        img (ndarray): Image array to be resized.
        size (tuple): Target size (w, h).
        return_scale (bool): Whether to return `w_scale` and `h_scale`.
        interpolation (str): Interpolation method, accepted values are
            "nearest", "bilinear", "bicubic", "area", "lanczos".
        out (ndarray): The storage for output.

    Returns:
        tuple or ndarray: `(resized_img, w_scale, h_scale)` or `resized_img`.
    """
    h, w = img.shape[:2]
    if isinstance(size, int):
        if h > w:
            new_h, new_w = size * h / w, size
        else:
            new_h, new_w = size, size * w / h
    elif isinstance(size, tuple):
        new_w, new_h = size
    else:
        raise TypeError(f'Size must be int or tuple, but got {type(size)}')
        
    new_w, new_h = int(new_w), int(new_h)
    
    if interpolation == 'nearest':
        interp = cv2.INTER_NEAREST
    elif interpolation == 'bilinear':
        interp = cv2.INTER_LINEAR
    elif interpolation == 'bicubic':
        interp = cv2.INTER_CUBIC
    elif interpolation == 'area':
        interp = cv2.INTER_AREA
    elif interpolation == 'lanczos':
        interp = cv2.INTER_LANCZOS4
    else:
        raise ValueError(f'interpolation must be "nearest", "bilinear", '
                         f'"bicubic", "area" or "lanczos", but got {interpolation}')
                         
    resized_img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    
    if not return_scale:
        return resized_img
    else:
        w_scale = new_w / w
        h_scale = new_h / h
        return resized_img, w_scale, h_scale
