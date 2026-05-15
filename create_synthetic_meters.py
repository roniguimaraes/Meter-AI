import cv2
import numpy as np
import os

# =============================================================================
# CONFIGURATION PARAMETERS
# =============================================================================

# Arquivos de entrada
METER_PATH = "mask/spot meter 1.png"
POINTER_PATH = "mask/spot pointer 1.png"
CENTER_PATH = "mask/spot center 1.png"

# Pasta de saída
OUTPUT_FOLDER = "crop"

# Ângulos
START_ANGLE = 10
END_ANGLE = 350
STEP_ANGLE = 1


# =============================================================================
# IMAGE LOADING
# =============================================================================

def load_images():
    meter = cv2.imread(METER_PATH, cv2.IMREAD_UNCHANGED)
    pointer = cv2.imread(POINTER_PATH, cv2.IMREAD_UNCHANGED)

    if meter is None:
        print(f"Error: Could not load meter image from {METER_PATH}")
        return None, None, None

    if pointer is None:
        print(f"Error: Could not load pointer image from {POINTER_PATH}")
        return None, None, None

    center = None
    if CENTER_PATH is not None and os.path.exists(CENTER_PATH):
        center = cv2.imread(CENTER_PATH, cv2.IMREAD_UNCHANGED)

    return meter, pointer, center


# =============================================================================
# DETECT PIVOT FROM CENTER CONTENT
# =============================================================================

def detect_pivot_from_center(center_img):
    if center_img.shape[2] != 4:
        raise ValueError("Center image must have alpha channel (RGBA).")

    alpha = center_img[:, :, 3]
    ys, xs = np.where(alpha > 0)

    if len(xs) == 0 or len(ys) == 0:
        return None

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    center_x = int((x_min + x_max) // 2)
    center_y = int((y_min + y_max) // 2)

    return (center_x, center_y)


# =============================================================================
# ALIGN CENTER CONTENT TO PIVOT
# =============================================================================

def align_center_to_pivot(center_img, pivot_point):
    alpha = center_img[:, :, 3]
    ys, xs = np.where(alpha > 0)

    if len(xs) == 0 or len(ys) == 0:
        return center_img

    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()

    content_center_x = (x_min + x_max) // 2
    content_center_y = (y_min + y_max) // 2

    dx = pivot_point[0] - content_center_x
    dy = pivot_point[1] - content_center_y

    M = np.float32([[1, 0, dx],
                    [0, 1, dy]])

    shifted = cv2.warpAffine(
        center_img,
        M,
        (center_img.shape[1], center_img.shape[0])
    )

    return shifted


# =============================================================================
# POINTER ROTATION
# =============================================================================

def rotate_pointer(pointer, angle, pivot_point):
    matrix = cv2.getRotationMatrix2D(pivot_point, angle, 1.0)
    return cv2.warpAffine(
        pointer,
        matrix,
        (pointer.shape[1], pointer.shape[0])
    )


# =============================================================================
# ALPHA OVERLAY
# =============================================================================

def alpha_overlay(base, overlay):
    result = base.copy()

    if overlay is None:
        return result

    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0
        for c in range(3):
            result[:, :, c] = (
                (1 - alpha) * result[:, :, c] +
                alpha * overlay[:, :, c]
            )

    return result


# =============================================================================
# ANGLE MAPPING
# =============================================================================

def map_angle(angle, start_angle, end_angle):
    return ((end_angle - angle) / (end_angle - start_angle)) * 360


# =============================================================================
# DATASET GENERATION
# =============================================================================

def create_synthetic_meter_images():

    meter, pointer, center = load_images()
    if meter is None or pointer is None or center is None:
        print("❌ Meter, pointer ou center mask não encontrados.")
        return False

    # -------------------------------------------------
    # PIVOT DETECTION
    # -------------------------------------------------

    pivot = detect_pivot_from_center(center)

    if pivot is None:
        print("❌ Falha ao detectar pivot a partir da center mask.")
        return False

    print(f"✅ Pivot detectado automaticamente: {pivot}")

    # -------------------------------------------------
    # ALIGN CENTER
    # -------------------------------------------------

    aligned_center = align_center_to_pivot(center, pivot)

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    angles = range(START_ANGLE, END_ANGLE + 1, STEP_ANGLE)

    csv_path = os.path.join(OUTPUT_FOLDER, "labels.csv")

    with open(csv_path, "w") as csv_file:
        csv_file.write("image_name,angle\n")

        for angle in angles:

            rotated_pointer = rotate_pointer(pointer, angle, pivot)

            img = alpha_overlay(meter, rotated_pointer)
            img = alpha_overlay(img, aligned_center)

            mapped_angle = (360 - angle) % 360
            filename = f"{OUTPUT_FOLDER}_{mapped_angle:.1f}.png"

            cv2.imwrite(os.path.join(OUTPUT_FOLDER, filename), img)
            csv_file.write(f"{filename},{mapped_angle:.1f}\n")

            print(
                f"Saved: {filename} | "
                f"raw: {angle:.1f}° → label: {mapped_angle:.1f}°"
            )

    print(f"Generated {len(angles)} synthetic images")
    return True

# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":

    print(
        f"Angle range: {START_ANGLE}° to {END_ANGLE}° "
        f"(step: {STEP_ANGLE}°)"
    )

    success = create_synthetic_meter_images()

    if success:
        print("✅ Synthetic image generation completed!")
    else:
        print("❌ Failed to generate images.")