"""
Calibration using a known-diameter coin measurement.
Much more reliable than checkerboard detection.

Usage:
    python calibrate_by_coin.py <known_coin_diameter_mm>

Example:
    python calibrate_by_coin.py 16
    
This will:
1. Capture a coin image from camera
2. Detect the coin diameter in pixels
3. Calculate mm_per_pixel = known_diameter_mm / detected_pixels
4. Save to calibration.json
"""

import cv2
import json
import numpy as np
import sys
import neoapi  # type: ignore


def detect_coin_diameter(img):
    """Detect coin diameter in pixels from camera image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    grey_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    _, thresh = cv2.threshold(grey_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3)
    
    edges = cv2.Canny(opening, 100, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    
    best_circle = None
    if contours:
        # Score contours by area × circularity
        best_contour = None
        best_score = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 1500:
                continue
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            circularity = 4 * np.pi * area / (perimeter ** 2)
            score = area * circularity
            
            if score > best_score:
                best_score = score
                best_contour = contour
        
        if best_contour is not None:
            (x, y), radius = cv2.minEnclosingCircle(best_contour)
            best_circle = (int(x), int(y), int(radius))
    
    # Fallback to Hough if no good contour found
    if best_circle is None:
        circles = cv2.HoughCircles(
            grey_blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=80,
            param1=100,
            param2=25,
            minRadius=80,
            maxRadius=220
        )
        if circles is not None:
            circles = np.round(circles[0]).astype('int')
            x_c, y_c, radius = max(circles, key=lambda c: c[2])
            best_circle = (x_c, y_c, radius)
    
    if best_circle is not None:
        x, y, r = best_circle
        diameter_px = 2 * r
        return diameter_px
    
    return None


def main():
    if len(sys.argv) < 2:
        print("Usage: python calibrate_by_coin.py <known_coin_diameter_mm>")
        print("Example: python calibrate_by_coin.py 16")
        sys.exit(1)
    
    known_diameter_mm = float(sys.argv[1])
    print(f"\n{'='*60}")
    print("Coin-Based Calibration")
    print(f"{'='*60}")
    print(f"Known coin diameter: {known_diameter_mm} mm")
    print("Waiting for camera connection...")
    
    try:
        camera = neoapi.Cam()
        camera.Connect()
        camera.f.ExposureTime.Set(18000)
        camera.f.Gain.Set(0)
        print("✓ Camera connected")
        
        # Capture and detect
        print("\nCapturing image...")
        cam_img = camera.GetImage()
        
        if cam_img.IsEmpty():
            print("✗ Camera returned empty image")
            sys.exit(1)
        
        img = cam_img.GetNPArray()
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        diameter_px = detect_coin_diameter(img)
        
        if diameter_px is None:
            print("✗ Could not detect coin in image")
            sys.exit(1)
        
        print(f"✓ Detected coin diameter: {diameter_px:.1f} pixels")
        
        mm_per_pixel = known_diameter_mm / diameter_px
        print(f"✓ Calculated mm_per_pixel: {mm_per_pixel:.8f}")
        print(f"   (1 pixel = {mm_per_pixel:.6f} mm)")
        
        # Save
        output_data = {
            'mm_per_pixel': float(mm_per_pixel),
            'method': 'coin_calibration',
            'known_diameter_mm': known_diameter_mm,
            'detected_diameter_px': float(diameter_px)
        }
        
        with open('calibration.json', 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2)
        
        print("\n✓ Calibration saved to calibration.json")
        print(f"{'='*60}\n")
        
    except Exception as exc:
        print(f"✗ Error: {exc}")
        sys.exit(1)


if __name__ == '__main__':
    main()
