import os
import cv2

# =========================
# Paths
# =========================
TXT_FILE = "./DATASET/aditi/image_ids.txt"
INPUT_DIR = "./DATASET/aditi/orientation_fixed"
OUTPUT_DIR = "./DATASET/aditi/enhanced_images"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# CLAHE configuration
# =========================
clahe = cv2.createCLAHE(
    clipLimit=10.0,
    tileGridSize=(8, 8)
)

# =========================
# Read image IDs
# =========================
with open(TXT_FILE, "r", encoding="utf-8") as f:
    image_ids = [line.strip() for line in f if line.strip()]


# =========================
# Process images
# =========================
processed = 0
missing = 0
failed = 0

for image_id in image_ids:

    # Add .png if extension is not present
    if not image_id.lower().endswith(
        (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    ):
        filename = image_id + ".png"
    else:
        filename = image_id

    input_path = os.path.join(INPUT_DIR, filename)
    output_path = os.path.join(OUTPUT_DIR, filename)

    # Check input image
    if not os.path.exists(input_path):
        print(f"[MISSING] {filename}")
        missing += 1
        continue

    # Read as grayscale
    image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print(f"[FAILED TO READ] {filename}")
        failed += 1
        continue

    # =====================================
    # VERSION B PREPROCESSING
    # =====================================

    # 1. Light noise reduction
    denoised = cv2.medianBlur(image, 3)

    # 2. Local contrast enhancement
    enhanced = clahe.apply(denoised)

    # 3. Adaptive thresholding
    thresholded = cv2.adaptiveThreshold(
    enhanced,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    41,
    18
)

    # Save processed image
    success = cv2.imwrite(output_path, thresholded)

    if success:
        processed += 1
        print(f"[OK] {filename}")
    else:
        failed += 1
        print(f"[FAILED TO SAVE] {filename}")


# =========================
# Summary
# =========================
print("\n==============================")
print("Version B processing complete")
print("==============================")
print(f"Total IDs      : {len(image_ids)}")
print(f"Processed      : {processed}")
print(f"Missing        : {missing}")
print(f"Failed         : {failed}")
print(f"Output folder  : {OUTPUT_DIR}")


#LESS AGGRESSUVE ENHANCEMENTS CODE

# import os
# import cv2

# # =========================
# # Paths
# # =========================

# TXT_FILE = "./DATASET/aditi/image_ids.txt"
# INPUT_DIR = "./DATASET/aditi/orientation_fixed"

# OUTPUT_DIR = "./DATASET/aditi/enhanced_final_images"

# GRAYSCALE_DIR = os.path.join(OUTPUT_DIR, "grayscale")
# BINARY_DIR = os.path.join(OUTPUT_DIR, "binary")

# os.makedirs(GRAYSCALE_DIR, exist_ok=True)
# os.makedirs(BINARY_DIR, exist_ok=True)

# # =========================
# # CLAHE configuration
# # =========================

# clahe = cv2.createCLAHE(
#     clipLimit=2.0,
#     tileGridSize=(8, 8)
# )

# # =========================
# # Read image IDs
# # =========================

# with open(TXT_FILE, "r", encoding="utf-8") as f:
#     image_ids = [line.strip() for line in f if line.strip()]

# # =========================
# # Process images
# # =========================

# processed = 0
# missing = 0
# failed = 0

# for image_id in image_ids:

#     # Add .png if extension is not present
#     if not image_id.lower().endswith(
#         (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
#     ):
#         filename = image_id + ".png"
#     else:
#         filename = image_id

#     input_path = os.path.join(INPUT_DIR, filename)

#     if not os.path.exists(input_path):
#         print(f"[MISSING] {filename}")
#         missing += 1
#         continue

#     # Read as grayscale
#     image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)

#     if image is None:
#         print(f"[FAILED TO READ] {filename}")
#         failed += 1
#         continue

#     # 1. CLAHE grayscale enhancement
#     enhanced = clahe.apply(image)

#     # 2. Adaptive thresholding
#     thresholded = cv2.adaptiveThreshold(
#         enhanced,
#         255,
#         cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
#         cv2.THRESH_BINARY,
#         41,
#         5
#     )

#     # 3. Save grayscale image
#     grayscale_path = os.path.join(GRAYSCALE_DIR, filename)

#     # 4. Save binary image
#     binary_path = os.path.join(BINARY_DIR, filename)

#     success1 = cv2.imwrite(grayscale_path, enhanced)
#     success2 = cv2.imwrite(binary_path, thresholded)

#     if success1 and success2:
#         processed += 1
#         print(f"[OK] {filename}")
#     else:
#         failed += 1
#         print(f"[FAILED TO SAVE] {filename}")

# # =========================
# # Summary
# # =========================

# print("\n==============================")
# print("Preprocessing complete")
# print("==============================")
# print(f"Total IDs      : {len(image_ids)}")
# print(f"Processed      : {processed}")
# print(f"Missing        : {missing}")
# print(f"Failed         : {failed}")
# print(f"Grayscale dir  : {GRAYSCALE_DIR}")
# print(f"Binary dir     : {BINARY_DIR}")
