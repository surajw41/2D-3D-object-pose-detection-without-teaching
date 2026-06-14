import argparse
import cv2
import json
import numpy as np


def estimate_mm_per_pixel_by_width(image_path: str, actual_width_mm: float):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Failed to open image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No contours found for width estimation")

    board_contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(board_contour)
    (width, height) = rect[1]
    width_px = max(width, height)
    if width_px <= 0:
        raise RuntimeError("Invalid board width detected")

    mm_per_pixel = actual_width_mm / width_px
    return {
        'mm_per_pixel': mm_per_pixel,
        'width_px': width_px,
        'actual_width_mm': actual_width_mm,
    }


def calibrate_from_checker(image_path: str, pattern_size=(39, 29), square_size_mm=1.5875):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Failed to open image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Histogram equalization for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    h, w = gray.shape[:2]
    scale = 1.0
    if max(w, h) > 1200:
        scale = 1200.0 / max(w, h)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    
    print(f"Image size: {gray.shape}, pattern: {pattern_size}")
    
    # Try multiple detection strategies
    flags_list = [
        cv2.CALIB_CB_FAST_CHECK | cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
        cv2.CALIB_CB_ADAPTIVE_THRESH,
        0
    ]
    
    found = False
    corners = None
    
    for attempt, flags in enumerate(flags_list):
        print(f"Attempt {attempt + 1}: flags={flags}")
        found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
        if found:
            print(f"✓ Checkerboard found on attempt {attempt + 1}")
            break
    
    if not found:
        raise RuntimeError("Checkerboard corners not found after all attempts. Verify the pattern size and image quality.")

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    corners = corners.reshape(-1, 2)
    
    print(f"Detected {len(corners)} corners (expected {pattern_size[0] * pattern_size[1]})")

    dx = []
    dy = []
    for y in range(pattern_size[1]):
        for x in range(pattern_size[0] - 1):
            i = y * pattern_size[0] + x
            dx.append(np.linalg.norm(corners[i + 1] - corners[i]))
    for y in range(pattern_size[1] - 1):
        for x in range(pattern_size[0]):
            i = y * pattern_size[0] + x
            dy.append(np.linalg.norm(corners[i + pattern_size[0]] - corners[i]))

    avg_dx = np.mean(dx)
    avg_dy = np.mean(dy)
    avg_pixel_size = (avg_dx + avg_dy) / 2.0
    mm_per_pixel = square_size_mm / avg_pixel_size

    return {
        'mm_per_pixel': mm_per_pixel,
        'avg_dx': avg_dx,
        'avg_dy': avg_dy,
        'avg_pixel_size': avg_pixel_size,
        'square_size_mm': square_size_mm,
    }


def main():
    parser = argparse.ArgumentParser(description='Compute mm per pixel from a checkerboard calibration image.')
    parser.add_argument('image', help='Path to the calibration image containing the checkerboard')
    parser.add_argument('--rows', type=int, default=29, help='Number of inner checkerboard rows (vertical corners)')
    parser.add_argument('--cols', type=int, default=39, help='Number of inner checkerboard columns (horizontal corners)')
    parser.add_argument('--square', type=float, default=1.5875, help='Square size in mm')
    parser.add_argument('--output', type=str, default='calibration.json', help='Output JSON file for calibration')
    parser.add_argument('--debug', action='store_true', help='Save debug visualization')
    args = parser.parse_args()

    try:
        result = calibrate_from_checker(args.image, pattern_size=(args.cols, args.rows), square_size_mm=args.square)
        print(f"mm_per_pixel: {result['mm_per_pixel']:.8f}")
        print(f"avg_dx: {result['avg_dx']:.3f} px")
        print(f"avg_dy: {result['avg_dy']:.3f} px")
        print(f"avg pixel square size: {result['avg_pixel_size']:.3f} px")
        print(f"square size: {result['square_size_mm']} mm")
        print(f"calibration: 1 px = {result['mm_per_pixel']:.8f} mm")
    except RuntimeError as exc:
        print(f"Chessboard corner detection failed: {exc}")
        print("Falling back to board-width estimation...")
        actual_width_mm = args.cols * args.square
        result = estimate_mm_per_pixel_by_width(args.image, actual_width_mm)
        print(f"mm_per_pixel: {result['mm_per_pixel']:.8f}")
        print(f"board width px: {result['width_px']:.2f}")
        print(f"actual width mm: {result['actual_width_mm']:.3f}")
        print(f"calibration: 1 px = {result['mm_per_pixel']:.8f} mm")
        
        if args.debug:
            # Save debug image
            img = cv2.imread(args.image)
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                cv2.imwrite('calibration_debug_threshold.bmp', thresh)
                print("✓ Saved calibration_debug_threshold.bmp")

    output_data = {'mm_per_pixel': float(result['mm_per_pixel'])}
    output_path = getattr(args, 'output', 'calibration.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2)
    print(f"Saved calibration to {output_path}")


if __name__ == '__main__':
    main()
