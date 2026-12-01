import os
import csv
import shutil
import argparse

from pathlib import Path
from PIL import Image

from paddleocr import DocImgOrientationClassification


# ============================================================
# CONFIG
# ============================================================

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)


# ============================================================
# PADDLEOCR
# ============================================================

def create_paddle_model(
    model_name="PP-LCNet_x1_0_doc_ori"
):

    print("\nLoading PaddleOCR orientation model...")
    print(f"Model: {model_name}")

    model = DocImgOrientationClassification(
        model_name=model_name
    )

    print("PaddleOCR model loaded.\n")

    return model


def get_paddle_orientation_and_confidence(
    model,
    image_path
):

    try:

        result = model.predict(
            str(image_path)
        )

        for res in result:

            data = res.json

            orientation = int(
                data["res"]["label_names"][0]
            )

            confidence = float(
                data["res"]["scores"][0]
            )

            return orientation, confidence

    except Exception as e:

        print(
            f"  PaddleOCR error: {e}"
        )

    return None, None


# ============================================================
# TESSERACT
# ============================================================

def get_tesseract_orientation_and_confidence(
    image_path
):

    import pytesseract

    try:

        image = Image.open(
            image_path
        )

        osd = pytesseract.image_to_osd(
            image
        )

        orientation = None
        confidence = None

        for line in osd.split("\n"):

            if line.startswith("Rotate:"):

                orientation = int(
                    line.split(
                        ":",
                        1
                    )[1].strip()
                )

            elif line.startswith(
                "Orientation confidence:"
            ):

                confidence = float(
                    line.split(
                        ":",
                        1
                    )[1].strip()
                )

        return orientation, confidence

    except Exception as e:

        print(
            f"  Tesseract error: {e}"
        )

        return None, None


# ============================================================
# ROTATION
# ============================================================

def rotate_to_upright(
    image,
    orientation
):

    if orientation == 0:

        return image


    elif orientation == 90:

        return image.rotate(
            270,
            expand=True
        )


    elif orientation == 180:

        return image.rotate(
            180,
            expand=True
        )


    elif orientation == 270:

        return image.rotate(
            90,
            expand=True
        )


    return None


# ============================================================
# STAGE 1 — PADDLE
# ============================================================

def run_paddle_stage(
    input_dir,
    paddle_output_dir,
    paddle_log_path,
    paddle_confidence_threshold,
    paddle_model_name
):

    input_dir = Path(
        input_dir
    )

    paddle_output_dir = Path(
        paddle_output_dir
    )


    paddle_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Load Paddle model ONCE
    # --------------------------------------------------------

    paddle_model = create_paddle_model(
        paddle_model_name
    )


    # --------------------------------------------------------
    # Find images
    # --------------------------------------------------------

    filenames = sorted(
        [
            p
            for p in input_dir.iterdir()
            if (
                p.is_file()
                and
                p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )


    print("\n")
    print("=" * 70)
    print("STAGE 1 — PADDLEOCR")
    print("=" * 70)

    print(
        f"Input:              {input_dir}"
    )

    print(
        f"Paddle output:      {paddle_output_dir}"
    )

    print(
        f"Images found:       {len(filenames)}"
    )

    print(
        f"Confidence threshold:"
        f" {paddle_confidence_threshold}"
    )

    print("=" * 70)


    log_rows = []


    # --------------------------------------------------------
    # Process every image
    # --------------------------------------------------------

    for index, input_path in enumerate(
        filenames,
        start=1
    ):

        print(
            f"\n[{index}/{len(filenames)}] "
            f"{input_path.name}"
        )


        output_path = (
            paddle_output_dir /
            input_path.name
        )


        try:

            (
                orientation,
                confidence
            ) = get_paddle_orientation_and_confidence(
                paddle_model,
                input_path
            )


            # =================================================
            # Paddle failed
            # =================================================

            if (
                orientation is None
                or
                confidence is None
            ):

                print(
                    "  Paddle could not determine "
                    "orientation."
                )

                print(
                    "  → Copying ORIGINAL image "
                    "to Paddle output."
                )


                shutil.copy2(
                    input_path,
                    output_path
                )


                log_rows.append(
                    {
                        "filename":
                            input_path.name,

                        "orientation":
                            None,

                        "confidence":
                            None,

                        "action":
                            "original_paddle_failed",
                    }
                )

                continue


            print(
                f"  Paddle orientation: "
                f"{orientation}°"
            )

            print(
                f"  Paddle confidence:  "
                f"{confidence:.4f}"
            )


            # =================================================
            # LOW CONFIDENCE
            # =================================================

            if (
                confidence
                <
                paddle_confidence_threshold
            ):

                print(
                    f"  LOW CONFIDENCE "
                    f"(< {paddle_confidence_threshold})"
                )

                print(
                    "  → Copying ORIGINAL image "
                    "to Paddle output."
                )


                shutil.copy2(
                    input_path,
                    output_path
                )


                action = (
                    "original_low_paddle_confidence"
                )


            # =================================================
            # HIGH CONFIDENCE
            # =================================================

            else:

                image = Image.open(
                    input_path
                )


                corrected = rotate_to_upright(
                    image,
                    orientation
                )


                if corrected is None:

                    print(
                        "  Invalid Paddle orientation."
                    )

                    print(
                        "  → Copying ORIGINAL image."
                    )


                    shutil.copy2(
                        input_path,
                        output_path
                    )


                    action = (
                        "original_invalid_paddle_orientation"
                    )


                else:

                    corrected.save(
                        output_path
                    )


                    print(
                        f"  → Saved Paddle-corrected "
                        f"image: {output_path}"
                    )


                    action = (
                        "paddle_rotated"
                    )


            log_rows.append(
                {
                    "filename":
                        input_path.name,

                    "orientation":
                        orientation,

                    "confidence":
                        confidence,

                    "action":
                        action,
                }
            )


        except Exception as e:

            print(
                f"  ERROR: {e}"
            )

            print(
                "  → Copying ORIGINAL image."
            )


            shutil.copy2(
                input_path,
                output_path
            )


            log_rows.append(
                {
                    "filename":
                        input_path.name,

                    "orientation":
                        None,

                    "confidence":
                        None,

                    "action":
                        "original_paddle_error",
                }
            )


    # ========================================================
    # SAVE PADDLE LOG
    # ========================================================

    if paddle_log_path:

        paddle_log_path = Path(
            paddle_log_path
        )


        paddle_log_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        with open(
            paddle_log_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "filename",
                    "orientation",
                    "confidence",
                    "action",
                ]
            )


            writer.writeheader()

            writer.writerows(
                log_rows
            )


    # ========================================================
    # PADDLE SUMMARY
    # ========================================================

    paddle_rotated = sum(
        row["action"]
        == "paddle_rotated"
        for row in log_rows
    )


    paddle_original = sum(
        row["action"]
        != "paddle_rotated"
        for row in log_rows
    )


    print("\n")
    print("=" * 70)
    print("PADDLE STAGE COMPLETE")
    print("=" * 70)

    print(
        f"Total images:       {len(log_rows)}"
    )

    print(
        f"Paddle rotated:     {paddle_rotated}"
    )

    print(
        f"Original copied:    {paddle_original}"
    )

    print("=" * 70)


# ============================================================
# STAGE 2 — TESSERACT
# ============================================================

def run_tesseract_stage(
    original_input_dir,
    paddle_output_dir,
    final_output_dir,
    tesseract_log_path,
    tesseract_confidence_threshold
):

    original_input_dir = Path(
        original_input_dir
    )

    paddle_output_dir = Path(
        paddle_output_dir
    )

    final_output_dir = Path(
        final_output_dir
    )


    final_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------------
    # Find ALL images in Paddle output
    # --------------------------------------------------------

    filenames = sorted(
        [
            p
            for p in paddle_output_dir.iterdir()
            if (
                p.is_file()
                and
                p.suffix.lower()
                in IMAGE_EXTENSIONS
            )
        ]
    )


    print("\n")
    print("=" * 70)
    print("STAGE 2 — TESSERACT")
    print("=" * 70)

    print(
        f"Paddle input:       {paddle_output_dir}"
    )

    print(
        f"Final output:       {final_output_dir}"
    )

    print(
        f"Images found:       {len(filenames)}"
    )

    print(
        f"Confidence threshold:"
        f" {tesseract_confidence_threshold}"
    )

    print("=" * 70)


    log_rows = []


    # --------------------------------------------------------
    # Process EVERY Paddle output image
    # --------------------------------------------------------

    for index, paddle_path in enumerate(
        filenames,
        start=1
    ):

        print(
            f"\n[{index}/{len(filenames)}] "
            f"{paddle_path.name}"
        )


        final_path = (
            final_output_dir /
            paddle_path.name
        )

        # --------------------------------------------------------
        # RESUME SUPPORT:
        # If Tesseract already produced the final image, skip it.
        # This allows the pipeline to resume after interruption.
        # --------------------------------------------------------
        if final_path.exists() and final_path.stat().st_size > 0:
            print(
                f"  → Already done, skipping Tesseract: "
                f"{final_path}"
            )
            continue


        # Original image corresponding to this file
        original_path = (
            original_input_dir /
            paddle_path.name
        )


        try:

            (
                orientation,
                confidence
            ) = get_tesseract_orientation_and_confidence(
                paddle_path
            )


            # =================================================
            # Tesseract failed
            # =================================================

            if (
                orientation is None
                or
                confidence is None
            ):

                print(
                    "  Tesseract could not determine "
                    "orientation."
                )

                print(
                    "  → Copying ORIGINAL image "
                    "to final folder."
                )


                if original_path.exists():

                    shutil.copy2(
                        original_path,
                        final_path
                    )

                else:

                    # Safety fallback:
                    # use Paddle output if original
                    # cannot be found.

                    shutil.copy2(
                        paddle_path,
                        final_path
                    )


                log_rows.append(
                    {
                        "filename":
                            paddle_path.name,

                        "orientation":
                            None,

                        "confidence":
                            None,

                        "action":
                            "original_tesseract_failed",
                    }
                )

                continue


            print(
                f"  Tesseract orientation: "
                f"{orientation}°"
            )

            print(
                f"  Tesseract confidence:  "
                f"{confidence:.4f}"
            )


            # =================================================
            # LOW CONFIDENCE
            # =================================================

            if (
                confidence
                <
                tesseract_confidence_threshold
            ):

                print(
                    f"  LOW CONFIDENCE "
                    f"(< {tesseract_confidence_threshold})"
                )

                print(
                    "  → Copying ORIGINAL image "
                    "to final folder."
                )


                if original_path.exists():

                    shutil.copy2(
                        original_path,
                        final_path
                    )

                    action = (
                        "original_low_tesseract_confidence"
                    )

                else:

                    print(
                        "  WARNING: Original image "
                        "not found."
                    )

                    print(
                        "  → Copying Paddle output "
                        "instead."
                    )


                    shutil.copy2(
                        paddle_path,
                        final_path
                    )

                    action = (
                        "paddle_output_original_missing"
                    )


            # =================================================
            # HIGH CONFIDENCE
            # =================================================

            else:

                image = Image.open(
                    paddle_path
                )


                corrected = rotate_to_upright(
                    image,
                    orientation
                )


                if corrected is None:

                    print(
                        "  Invalid Tesseract orientation."
                    )

                    print(
                        "  → Copying ORIGINAL image "
                        "to final folder."
                    )


                    if original_path.exists():

                        shutil.copy2(
                            original_path,
                            final_path
                        )

                        action = (
                            "original_invalid_tesseract_orientation"
                        )

                    else:

                        shutil.copy2(
                            paddle_path,
                            final_path
                        )

                        action = (
                            "paddle_output_original_missing"
                        )


                else:

                    corrected.save(
                        final_path
                    )


                    print(
                        f"  → Saved final image: "
                        f"{final_path}"
                    )


                    action = (
                        "tesseract_rotated"
                    )


            log_rows.append(
                {
                    "filename":
                        paddle_path.name,

                    "orientation":
                        orientation,

                    "confidence":
                        confidence,

                    "action":
                        action,
                }
            )


        except Exception as e:

            print(
                f"  ERROR: {e}"
            )

            print(
                "  → Copying ORIGINAL image "
                "to final folder."
            )


            if original_path.exists():

                shutil.copy2(
                    original_path,
                    final_path
                )

                action = (
                    "original_tesseract_error"
                )

            else:

                shutil.copy2(
                    paddle_path,
                    final_path
                )

                action = (
                    "paddle_output_tesseract_error"
                )


            log_rows.append(
                {
                    "filename":
                        paddle_path.name,

                    "orientation":
                        None,

                    "confidence":
                        None,

                    "action":
                        action,
                }
            )


    # ========================================================
    # SAVE TESSERACT LOG
    # ========================================================

    if tesseract_log_path:

        tesseract_log_path = Path(
            tesseract_log_path
        )


        tesseract_log_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        with open(
            tesseract_log_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "filename",
                    "orientation",
                    "confidence",
                    "action",
                ]
            )


            writer.writeheader()

            writer.writerows(
                log_rows
            )


    # ========================================================
    # TESSERACT SUMMARY
    # ========================================================

    tesseract_rotated = sum(
        row["action"]
        == "tesseract_rotated"
        for row in log_rows
    )


    tesseract_original = sum(
        row["action"]
        != "tesseract_rotated"
        for row in log_rows
    )


    print("\n")
    print("=" * 70)
    print("TESSERACT STAGE COMPLETE")
    print("=" * 70)

    print(
        f"Total images:       {len(log_rows)}"
    )

    print(
        f"Tesseract rotated:  {tesseract_rotated}"
    )

    print(
        f"Original copied:    {tesseract_original}"
    )

    print("=" * 70)


# ============================================================
# MAIN PIPELINE
# ============================================================

def process_pipeline(
    input_dir,
    paddle_output_dir,
    final_output_dir,
    paddle_log_path,
    tesseract_log_path,
    paddle_confidence_threshold,
    tesseract_confidence_threshold,
    paddle_model_name
):

    # ========================================================
    # STAGE 1
    # ========================================================

    # ========================================================
    # STAGE 1
    # Paddle is already complete, so do NOT rerun it.
    # ========================================================

    print("\nSkipping PaddleOCR stage — existing Paddle results will be used.")


    # ========================================================
    # STAGE 2
    # ========================================================

    run_tesseract_stage(
        original_input_dir=input_dir,

        paddle_output_dir=paddle_output_dir,

        final_output_dir=final_output_dir,

        tesseract_log_path=tesseract_log_path,

        tesseract_confidence_threshold=
            tesseract_confidence_threshold,
    )


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "Two-stage patent image orientation pipeline: "
            "PaddleOCR followed by Tesseract OSD."
        )
    )


    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    parser.add_argument(
        "--input-dir",
        required=True,
        help=(
            "Original dataset directory."
        )
    )


    # --------------------------------------------------------
    # Paddle intermediate output
    # --------------------------------------------------------

    parser.add_argument(
        "--paddle-output-dir",
        required=True,
        help=(
            "Directory containing the complete "
            "Paddle stage result."
        )
    )


    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    parser.add_argument(
        "--final-output-dir",
        required=True,
        help=(
            "Final directory containing images "
            "after both stages."
        )
    )


    # --------------------------------------------------------
    # Logs
    # --------------------------------------------------------

    parser.add_argument(
        "--paddle-log-path",
        default="paddle_orientation_log.csv",
        help=(
            "CSV log for Paddle stage."
        )
    )


    parser.add_argument(
        "--tesseract-log-path",
        default="tesseract_orientation_log.csv",
        help=(
            "CSV log for Tesseract stage."
        )
    )


    # --------------------------------------------------------
    # Paddle confidence
    # --------------------------------------------------------

    parser.add_argument(
        "--paddle-confidence-threshold",
        type=float,
        default=0.65,
        help=(
            "Paddle confidence threshold. "
            "Below this, the ORIGINAL image is "
            "saved to the Paddle output."
        )
    )


    # --------------------------------------------------------
    # Tesseract confidence
    # --------------------------------------------------------

    parser.add_argument(
        "--tesseract-confidence-threshold",
        type=float,
        default=5.0,
        help=(
            "Tesseract orientation confidence threshold. "
            "Below this, the ORIGINAL image is "
            "saved to the final output."
        )
    )


    # --------------------------------------------------------
    # Paddle model
    # --------------------------------------------------------

    parser.add_argument(
        "--paddle-model-name",
        default="PP-LCNet_x1_0_doc_ori",
        help=(
            "PaddleOCR document orientation model."
        )
    )


    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    args = parse_args()


    process_pipeline(

        input_dir=args.input_dir,

        paddle_output_dir=args.paddle_output_dir,

        final_output_dir=args.final_output_dir,

        paddle_log_path=args.paddle_log_path,

        tesseract_log_path=args.tesseract_log_path,

        paddle_confidence_threshold=
            args.paddle_confidence_threshold,

        tesseract_confidence_threshold=
            args.tesseract_confidence_threshold,

        paddle_model_name=
            args.paddle_model_name,
    )
    
'''python set_all_orientation_image_0.py \
    --input-dir ./DATASET/images \
    --paddle-output-dir ./DATASET/paddle_result \
    --final-output-dir ./DATASET/final_rotated_images \
    --paddle-log-path ./DATASET/paddle_orientation_log.csv \
    --tesseract-log-path ./DATASET/tesseract_orientation_log.csv \
    --paddle-confidence-threshold 0.90 \
    --tesseract-confidence-threshold 5.0'''