import cv2
import numpy as np
import glob

# =========================
# Calibration settings
# =========================
# Number of internal corners in the checkerboard
CHECKERBOARD = (6, 8)  # (columns, rows) of internal corners
SQUARE_SIZE = 0.025    # size of one square in meters (25 mm)

# =========================
# Prepare object points
# =========================
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 3D points in real world
imgpoints = []  # 2D points in image plane

# =========================
# Load calibration images
# =========================
images = glob.glob('data/intrinsic_calibration/*.png')  # folder with your images

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Find the chess board corners
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        objpoints.append(objp)

        # Refine corner locations
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_subpix = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners_subpix)

        # Draw and display the corners
        cv2.drawChessboardCorners(img, CHECKERBOARD, corners_subpix, ret)
        cv2.imshow('Corners', img)
        cv2.waitKey(100)

cv2.destroyAllWindows()

# =========================
# Calibrate camera
# =========================
ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None
)

print("Calibration RMS error:", ret)
print("Camera intrinsic matrix (K):\n", camera_matrix)
print("Distortion coefficients:\n", dist_coeffs)

# =========================
# Save results
# =========================
# np.savez("camera_calib_orbb_one.npz", K=camera_matrix, dist=dist_coeffs, rvecs=rvecs, tvecs=tvecs)
np.savez("intrinsic.npz", K=camera_matrix, dist=dist_coeffs, rvecs=rvecs, tvecs=tvecs)
# np.savez("camera_calib_orbb_962.npz", K=camera_matrix, dist=dist_coeffs, rvecs=rvecs, tvecs=tvecs)

# =========================
# Example: Undistort an image
# =========================
img = cv2.imread(images[0])
h, w = img.shape[:2]
new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(camera_matrix, dist_coeffs, (w, h), 1, (w, h))
undistorted = cv2.undistort(img, camera_matrix, dist_coeffs, None, new_camera_matrix)

cv2.imshow("Original", img)
cv2.imshow("Undistorted", undistorted)
cv2.waitKey(0)
cv2.destroyAllWindows()
