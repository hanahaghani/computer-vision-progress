import cv2 as cv
import numpy as np
import glob

#import data
img_dir="/home/pc/Documents/opencv/open-cv project/document img rectification/data"
image_paths = sorted(glob.glob(img_dir + "/*.jpg"))

print("Number of images:", len(image_paths))

image_path = image_paths[2]
image = cv.imread(image_path)
print("Image shape:", image.shape)