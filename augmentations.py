#!/usr/bin/env python3
"""
Augmentations para medidores industriais
Inclui:
- Shift
- Scale
- Rotation
- Perspective
- JPEG compression
- Gaussian blur
- Motion blur
- Gaussian noise
- Brightness / Contrast
- Gamma
- Vignette
- Random occlusion
"""

import cv2
import numpy as np

# =============================================================================
# CONFIGURAÇÃO GLOBAL
# =============================================================================

AUG_CONFIG = {
    "enabled": False,

    "shift": {"max_shift": 5, "prob": 0.5},
    "scale": {"range": 0.02, "prob": 0.5},
    "rotation": {"max_angle": 0.5, "prob": 0.5},

    "perspective": {"strength": 0.04, "prob": 0.5},

    "gaussian_blur": {"prob": 0.5, "kernel": 3},
    "motion_blur": {"prob": 0.0, "max_kernel": 5},

    "gaussian_noise": {"prob": 0.5, "std": 0.02},

    "brightness_contrast": {
        "prob": 0.0,
        "brightness_range": 0.15,
        "contrast_range": 0.15
    },

    "gamma": {"prob": 0.0, "range": 0.2},

    "vignette": {"prob": 0.0, "strength": 0.5},

    "jpeg": {"prob": 0.0, "quality_range": (60, 95)},

    "occlusion": {"prob": 0.0, "size": 20}
}

# =============================================================================
# GEOMÉTRICAS
# =============================================================================

def random_shift(img, max_shift):
    shift_x = np.random.randint(-max_shift, max_shift + 1)
    shift_y = np.random.randint(-max_shift, max_shift + 1)

    h, w = img.shape[:2]
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])

    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_scale(img, scale_range):
    scale = 1 + np.random.uniform(-scale_range, scale_range)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), 0, scale)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_rotation(img, max_angle):
    angle = np.random.uniform(-max_angle, max_angle)
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def random_perspective(img, strength):
    h, w = img.shape[:2]

    margin_x = w * strength
    margin_y = h * strength

    src = np.float32([
        [0, 0],
        [w, 0],
        [0, h],
        [w, h]
    ])

    dst = np.float32([
        [np.random.uniform(0, margin_x), np.random.uniform(0, margin_y)],
        [w - np.random.uniform(0, margin_x), np.random.uniform(0, margin_y)],
        [np.random.uniform(0, margin_x), h - np.random.uniform(0, margin_y)],
        [w - np.random.uniform(0, margin_x), h - np.random.uniform(0, margin_y)]
    ])

    M = cv2.getPerspectiveTransform(src, dst)

    return cv2.warpPerspective(
        img,
        M,
        (w, h),
        borderMode=cv2.BORDER_REFLECT
    )

# =============================================================================
# FOTOMÉTRICAS
# =============================================================================

def gaussian_blur(img, kernel):
    return cv2.GaussianBlur(img, (kernel, kernel), 0)


def motion_blur(img, max_kernel):
    k = np.random.randint(3, max_kernel + 1)
    kernel = np.zeros((k, k))
    kernel[k // 2, :] = 1.0
    kernel /= k
    return cv2.filter2D(img, -1, kernel)


def gaussian_noise(img, std):
    noise = np.random.normal(0, std, img.shape)
    img = img + noise
    return np.clip(img, 0, 1)


def brightness_contrast(img, brightness_range, contrast_range):
    alpha = 1 + np.random.uniform(-contrast_range, contrast_range)
    beta = np.random.uniform(-brightness_range, brightness_range)
    img = img * alpha + beta
    return np.clip(img, 0, 1)


def gamma_correction(img, gamma_range):
    gamma = 1 + np.random.uniform(-gamma_range, gamma_range)
    inv_gamma = 1.0 / gamma
    img = np.power(img, inv_gamma)
    return np.clip(img, 0, 1)


def vignette(img, strength):
    h, w = img.shape[:2]

    kernel_x = cv2.getGaussianKernel(w, w * strength)
    kernel_y = cv2.getGaussianKernel(h, h * strength)

    kernel = kernel_y @ kernel_x.T
    mask = kernel / kernel.max()

    return img * mask[..., np.newaxis]


def jpeg_compression(img, quality_range):
    quality = np.random.randint(*quality_range)

    img_uint8 = (img * 255).astype(np.uint8)

    _, enc = cv2.imencode(
        ".jpg",
        img_uint8,
        [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    )

    dec = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)

    return dec.astype(np.float32) / 255.0


def random_occlusion(img, size):
    h, w = img.shape[:2]

    x = np.random.randint(0, w - size)
    y = np.random.randint(0, h - size)

    img[y:y + size, x:x + size] = 0

    return img

# =============================================================================
# PIPELINE
# =============================================================================

def apply_augmentations(img):

    if not AUG_CONFIG["enabled"]:
        return img

    if np.random.rand() < AUG_CONFIG["shift"]["prob"]:
        img = random_shift(img, AUG_CONFIG["shift"]["max_shift"])

    if np.random.rand() < AUG_CONFIG["scale"]["prob"]:
        img = random_scale(img, AUG_CONFIG["scale"]["range"])

    if np.random.rand() < AUG_CONFIG["rotation"]["prob"]:
        img = random_rotation(img, AUG_CONFIG["rotation"]["max_angle"])

    if np.random.rand() < AUG_CONFIG["perspective"]["prob"]:
        img = random_perspective(img, AUG_CONFIG["perspective"]["strength"])

    if np.random.rand() < AUG_CONFIG["gaussian_blur"]["prob"]:
        img = gaussian_blur(img, AUG_CONFIG["gaussian_blur"]["kernel"])

    if np.random.rand() < AUG_CONFIG["motion_blur"]["prob"]:
        img = motion_blur(img, AUG_CONFIG["motion_blur"]["max_kernel"])

    if np.random.rand() < AUG_CONFIG["gaussian_noise"]["prob"]:
        img = gaussian_noise(img, AUG_CONFIG["gaussian_noise"]["std"])

    if np.random.rand() < AUG_CONFIG["brightness_contrast"]["prob"]:
        img = brightness_contrast(
            img,
            AUG_CONFIG["brightness_contrast"]["brightness_range"],
            AUG_CONFIG["brightness_contrast"]["contrast_range"]
        )

    if np.random.rand() < AUG_CONFIG["gamma"]["prob"]:
        img = gamma_correction(img, AUG_CONFIG["gamma"]["range"])

    if np.random.rand() < AUG_CONFIG["vignette"]["prob"]:
        img = vignette(img, AUG_CONFIG["vignette"]["strength"])

    if np.random.rand() < AUG_CONFIG["jpeg"]["prob"]:
        img = jpeg_compression(img, AUG_CONFIG["jpeg"]["quality_range"])

    if np.random.rand() < AUG_CONFIG["occlusion"]["prob"]:
        img = random_occlusion(img, AUG_CONFIG["occlusion"]["size"])

    return img