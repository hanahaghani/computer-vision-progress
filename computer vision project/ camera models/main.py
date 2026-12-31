import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

k=np.array([
    [800 , 0 , 320],
    [ 0 , 810 , 240],
    [ 0 , 0 , 1 ]
], dtype=np.float64)

dist=np.array([
    -0.2,0.05,0.001,-0.002,0.0
],dtype=np.float64)

width=640
height=480
img_size=(width,height)

board_size=(9,6)
square_size=0.025

objp=np.zeros((board_size[0]*board_size[1],3),dtype=np.float64)
objp[:,:2]=np.mgrid[
    0:board_size[0],
    0:board_size[1]
].T.reshape(-1,2)*square_size

print("camara matrix:",k)
print('\n distortion:',dist)
print('\n img size:' , img_size)
print("\n check point shape:",objp.shape)
print('\n frist 5 points:',objp[:5])

num_views=15
object_point=[]
img_point=[]
camera_poses=[]
np.random.seed(42)
for i in range(num_views):
    rvec=np.array([
        np.random.uniform(-0.3,0.3),
        np.random.uniform(-0.3,0.3),
        np.random.uniform(-0.2,0.2)
    ], dtype=np.float64)
    tvec=np.array([
        np.random.uniform(-0.08,0.08),
        np.random.uniform(-0.06,0.06),
        np.random.uniform(0.5,0.9)
    ], dtype=np.float64)

    project_point,_=cv.projectPoints(objp,rvec,tvec,k,dist)

    object_point.append(objp.copy())
    img_point.append(project_point.astype(np.float32))
    camera_poses.append((rvec.copy(),tvec.copy()))

print("num of views:",len(object_point))
print('\n obj point shape:',object_point[0].shape)
print('\n img point shape:',img_point[0].shape)
print("\n", img_point[0][:5])

print("Number of camera poses:", len(camera_poses))
print("Number of object views:", len(object_point))
print("Number of image views:", len(img_point))

ret, K_estimated, dist_estimated, rvecs_estimated, tvecs_estimated = cv.calibrateCamera(
    object_point,img_point,img_size,None,None
)

print("Calibration RMS Error:", ret)
print("\nEstimated Camera Matrix:")
print(K_estimated)
print("\nEstimated Distortion Coefficients:")
print(dist_estimated)
print("\nNumber of estimated poses:", len(rvecs_estimated))

board_cols = board_size[0] + 1
board_rows = board_size[1] + 1

square_px = 80

board = np.zeros(
    (board_rows * square_px, board_cols * square_px),
    dtype=np.uint8
)

for row in range(board_rows):
    for col in range(board_cols):
        color = 255 if (row + col) % 2 == 0 else 0

        x1 = col * square_px
        y1 = row * square_px

        x2 = x1 + square_px
        y2 = y1 + square_px

        cv.rectangle(board,(x1, y1),(x2, y2),color,-1)

plt.figure(figsize=(7, 5))
plt.imshow(board, cmap="gray")
plt.title("Synthetic Checkerboard")
plt.axis("off")
plt.show()

src = np.array([
    [0, 0],
    [board.shape[1] - 1, 0],
    [board.shape[1] - 1, board.shape[0] - 1],
    [0, board.shape[0] - 1]
], dtype=np.float32)

synthetic_images = []

for i in range(num_views):

    x_shift = np.random.randint(-50, 50)
    y_shift = np.random.randint(-40, 40)

    dst = np.array([
        [100 + x_shift, 50 + y_shift],
        [540 + x_shift, 70 + y_shift],
        [580 + x_shift, 420 + y_shift],
        [80 + x_shift, 400 + y_shift]
    ], dtype=np.float32)

    H = cv.getPerspectiveTransform(src, dst)

    warped = cv.warpPerspective(board,H,img_size)

    synthetic_images.append(warped)

fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for i, ax in enumerate(axes.flat):
    ax.imshow(synthetic_images[i], cmap="gray")
    ax.set_title(f"View {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.show()

map_x, map_y = cv.initUndistortRectifyMap(k,dist,None,k,img_size,cv.CV_32FC1)

distorted_images = []

for img in synthetic_images:
    distorted = cv.remap(
        img,map_x,map_y,interpolation=cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT
    )
    distorted_images.append(distorted)

fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for i, ax in enumerate(axes.flat):
    ax.imshow(distorted_images[i], cmap="gray")
    ax.set_title(f"Distorted View {i + 1}")
    ax.axis("off")

plt.tight_layout()
plt.savefig("/home/pc/Documents/computer vision/ camera models/plot/plot_cali.png")
plt.close()

for i, img in enumerate(synthetic_images):

    cv.imwrite(f"/home/pc/Documents/computer vision/ camera models/data/view_{i + 1:02d}.png",img)

for i, img in enumerate(distorted_images):

    cv.imwrite(f"/home/pc/Documents/computer vision/ camera models/data/distorted_{i + 1:02d}.png",img)

print("All images saved successfully.")

ret, camera_matrix, distortion_coefficients, rvecs, tvecs = cv.calibrateCamera(
    object_point,img_point,img_size,None,None
)

print("Calibration RMS Error:", ret)
print("\nEstimated Camera Matrix:",camera_matrix)
print("\nEstimated Distortion Coefficients:",distortion_coefficients)
print("\nNumber of Rotation Vectors:", len(rvecs))
print("Number of Translation Vectors:", len(tvecs))


print("\nReal Camera Matrix:",k)
print("\nEstimated Camera Matrix:",camera_matrix)
print("\nCamera Matrix Difference:",camera_matrix -k)
print("\nReal Distortion Coefficients:",dist)
print("\nEstimated Distortion Coefficients:",distortion_coefficients.ravel())
print("\nDistortion Difference:",distortion_coefficients.ravel() - dist)

total_error = 0
view_errors = []

for i in range(len(object_point)):

    projected_points, _ = cv.projectPoints(
        object_point[i],rvecs[i],tvecs[i],camera_matrix,distortion_coefficients
    )
    original_point=img_point[i].astype(np.float64)

    error = cv.norm(original_point,projected_points,cv.NORM_L2) / len(projected_points)

    view_errors.append(error)
    total_error += error

mean_error = total_error / len(object_point)

for i, error in enumerate(view_errors):
    print(f"View {i + 1}: {error:.6f}")

print("\nMean Reprojection Error:", mean_error)

new_camera_matrix, roi = cv.getOptimalNewCameraMatrix(
    camera_matrix,distortion_coefficients,img_size,1,img_size
)

undistorted_images = []

for img in distorted_images:

    undistorted = cv.undistort(
        img,camera_matrix,distortion_coefficients,None,new_camera_matrix
    )
    x, y, w, h = roi
    undistorted = undistorted[y:y+h, x:x+w]
    undistorted_images.append(undistorted)

fig, axes = plt.subplots(2, 3, figsize=(12, 7))

for i in range(3):
    axes[0, i].imshow(distorted_images[i], cmap="gray")
    axes[0, i].set_title(f"Distorted Image {i + 1}")
    axes[0, i].axis("off")

    axes[1, i].imshow(undistorted_images[i], cmap="gray")
    axes[1, i].set_title(f"Undistorted Image {i + 1}")
    axes[1, i].axis("off")

plt.tight_layout()
plt.savefig("/home/pc/Documents/computer vision/ camera models/plot/undistortion_comparison.png", dpi=150)
plt.close()

for i, img in enumerate(undistorted_images):
    cv.imwrite(f"/home/pc/Documents/computer vision/ camera models/data/undistorted/undistorted_{i + 1:02d}.png",img)

print("\nUndistorted images saved successfully.")

weak_object_points = []
weak_image_points = []

np.random.seed(100)

for i in range(15):

    rvec = np.array([
        np.random.uniform(-0.015, 0.015),
        np.random.uniform(-0.015, 0.015),
        np.random.uniform(-0.01, 0.01)
    ], dtype=np.float64)

    tvec = np.array([
        np.random.uniform(-0.02, 0.02),
        np.random.uniform(-0.02, 0.02),
        np.random.uniform(0.7, 0.8)
    ], dtype=np.float64)

    projected_points, _ = cv.projectPoints(objp,rvec,tvec,k,dist)

    weak_object_points.append(objp.copy())
    weak_image_points.append(
        projected_points.astype(np.float32)
    )


# Calibrate using low-diversity views
weak_ret, weak_camera_matrix, weak_distortion, weak_rvecs, weak_tvecs = cv.calibrateCamera(
    weak_object_points,
    weak_image_points,
    img_size,
    None,
    None
)

print("\n========== LOW-DIVERSITY CALIBRATION ==========")

print("RMS Error:", weak_ret)

print("\nEstimated Camera Matrix:")
print(weak_camera_matrix)

print("\nEstimated Distortion:")
print(weak_distortion.ravel())

print("\nCamera Matrix Difference:")
print(weak_camera_matrix - k)

print("\nDistortion Difference:")
print(weak_distortion.ravel() - dist)


# ==========================================
# 17. Generate Stereo Camera Dataset
# ==========================================

stereo_object_points = []
stereo_image_points_left = []
stereo_image_points_right = []

# Relative rotation between the two cameras
R_relative = np.eye(3, dtype=np.float64)

# Distance between the two virtual cameras: 12 cm
T_relative = np.array([
    [-0.12],
    [0.0],
    [0.0]
], dtype=np.float64)

for i in range(num_views):

    rvec_left, tvec_left = camera_poses[i]

    R_left, _ = cv.Rodrigues(rvec_left)

    R_right = R_relative @ R_left
    tvec_right = R_relative @ tvec_left.reshape(3, 1) + T_relative

    rvec_right, _ = cv.Rodrigues(R_right)

    points_left, _ = cv.projectPoints(objp,rvec_left,tvec_left,k,dist)
    
    points_right, _ = cv.projectPoints(objp,rvec_right,tvec_right,k,dist)

    stereo_object_points.append(objp.copy())

    stereo_image_points_left.append(points_left.astype(np.float32))

    stereo_image_points_right.append(points_right.astype(np.float32))

stereo_flags = cv.CALIB_FIX_INTRINSIC

stereo_rms, camera_matrix_left, dist_left, camera_matrix_right, dist_right, R_estimated, T_estimated, E, F = cv.stereoCalibrate(
    stereo_object_points,stereo_image_points_left,stereo_image_points_right,camera_matrix.copy(),
    distortion_coefficients.copy(),camera_matrix.copy(),distortion_coefficients.copy(),img_size,
    flags=stereo_flags
)

print("\nStereo RMS Error:",stereo_rms)

print("\nEstimated Rotation:",R_estimated)

print("\nEstimated Translation:",T_estimated)

print("\nReal Translation:",T_relative)

print("\nEstimated Baseline:",np.linalg.norm(T_estimated))

print("\nReal Baseline:",np.linalg.norm(T_relative))

print("\nFundamental Matrix:",F)

np.savez(
    "/home/pc/Documents/computer vision/ camera models/result/stereo_calibration.npz",R=R_estimated,T=T_estimated,E=E,F=F,stereo_rms=stereo_rms
)

print("\nStereo calibration results saved successfully.")