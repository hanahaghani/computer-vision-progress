import cv2 as cv
import numpy as np

def document_extraction_canny(img):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    blur=cv.GaussianBlur(gray,(5,5),0)

    canny=cv.Canny(blur,50,150)

    contours, hierarchy = cv.findContours(canny.copy(),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)

    contour_img = img.copy()

    cv.drawContours(contour_img,contours,-1,(0, 255, 0),2)
    return contour_img

def document_extraction_thrashold(img):
    gray=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    blur=cv.GaussianBlur(gray,(5,5),0)
    mask=cv.adaptiveThreshold(blur,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY_INV,11,2)

    contours, hierarchy = cv.findContours(mask.copy(),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)

    contour_img = img.copy()

    cv.drawContours(contour_img,contours,-1,(0, 255, 0),2)
    return contour_img