import cv2 as cv
import numpy as np 

img=np.zeros((600,800,3),dtype=np.uint8)
cv.rectangle(img,(150,100),(650,450),(255,255,255),-1)
cv.imshow("img",img)
cv.waitKey()