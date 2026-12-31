import cv2 as cv
import numpy as np 

def threshold_segmentation(img):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    _,mask=cv.threshold(gray,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)

    return mask

def adaptive_threshold(img):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    mask=cv.adaptiveThreshold(gray,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY,11,2)
    
    return mask

def color_segmentation(img):
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    lower=np.array([0,40,40])
    upper=np.array([25,255,255])
    mask=cv.inRange(hsv,lower,upper)
    return mask

def edge_segmentation(img):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    blur=cv.GaussianBlur(gray,(5,5),0)
    edge=cv.Canny(blur,50,150)
    return edge
    