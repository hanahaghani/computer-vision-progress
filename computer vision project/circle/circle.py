import cv2 as cv
import numpy as np


cap = cv.VideoCapture("/home/pc/Documents/computer vision/circle/InShot_20261208_114226098 (1).mp4")

w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv.CAP_PROP_FPS)

print(cap.isOpened())
print(w, h, fps)

fourcc = cv.VideoWriter.fourcc(*"mp4v")
out = cv.VideoWriter("output.mp4", fourcc, fps, (w, h))


while True:
    ret, frame = cap.read()

    if not ret:
        break

    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # red mask
    lower_red = np.array([0, 100, 100])
    upper_red = np.array([10, 255, 255])
    mask_red = cv.inRange(hsv, lower_red, upper_red)

    contours_red, _ = cv.findContours(
        mask_red, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if contours_red:
        largest_red = max(contours_red, key=cv.contourArea)
        m_red = cv.moments(largest_red)

        if m_red["m00"] != 0:
            cx_red = int(m_red["m10"] / m_red["m00"])
            cy_red = int(m_red["m01"] / m_red["m00"])

            cv.circle(frame, (cx_red, cy_red), 5, (0, 0, 255), -1)

    # green mask
    lower_green = np.array([35, 100, 100])
    upper_green = np.array([85, 255, 255])
    mask_green = cv.inRange(hsv, lower_green, upper_green)

    contours_green, _ = cv.findContours(
        mask_green, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if contours_green:
        largest_green = max(contours_green, key=cv.contourArea)
        m_green = cv.moments(largest_green)

        if m_green["m00"] != 0:
            cx_green = int(m_green["m10"] / m_green["m00"])
            cy_green = int(m_green["m01"] / m_green["m00"])

            cv.circle(frame, (cx_green, cy_green), 5, (0, 255, 0), -1)

    # blue mask
    lower_blue = np.array([90, 100, 100])
    upper_blue = np.array([130, 255, 255])
    mask_blue = cv.inRange(hsv, lower_blue, upper_blue)

    contours_blue, _ = cv.findContours(
        mask_blue, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if contours_blue:
        largest_blue = max(contours_blue, key=cv.contourArea)
        m_blue = cv.moments(largest_blue)

        if m_blue["m00"] != 0:
            cx_blue = int(m_blue["m10"] / m_blue["m00"])
            cy_blue = int(m_blue["m01"] / m_blue["m00"])

            cv.circle(frame, (cx_blue, cy_blue), 5, (255, 0, 0), -1)

    # yellow mask
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv.inRange(hsv, lower_yellow, upper_yellow)

    contours_yellow, _ = cv.findContours(
        mask_yellow, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    if contours_yellow:
        largest_yellow = max(contours_yellow, key=cv.contourArea)
        m_yellow = cv.moments(largest_yellow)

        if m_yellow["m00"] != 0:
            cx_yellow = int(m_yellow["m10"] / m_yellow["m00"])
            cy_yellow = int(m_yellow["m01"] / m_yellow["m00"])

            cv.circle(frame, (cx_yellow, cy_yellow), 5, (0, 255, 255), -1)

    out.write(frame)

    cv.imshow("Tracking", frame)

    if cv.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
out.release()
cv.destroyAllWindows()