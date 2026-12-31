import cv2 as cv
import numpy as np
import glob
import matplotlib.pyplot as plt

from utils.pipline import document_extraction_canny,document_extraction_thrashold

#import data
img_dir="/home/pc/Documents/opencv/open-cv project/document img rectification/data"
image_paths = sorted(glob.glob(img_dir + "/*.jpg"))

print("Number of images:", len(image_paths))

image_path = image_paths[2]
image = cv.imread(image_path)
print("Image shape:", image.shape)

for i in range(len(image_path)):
    image_path = image_paths[i]
    image = cv.imread(image_path)


    #pipline 1
    docC=document_extraction_canny(image)

    #pipline 2
    docA=document_extraction_thrashold(image)

    #plot
    plt.figure(figsize=(20, 15))
    
    plt.subplot(1, 3, 1)
    plt.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.imshow(docC,cmap="gray")
    plt.title("canny")
    plt.axis("off")


    plt.subplot(1, 3, 3)
    plt.imshow(docA,cmap="gray")
    plt.title("adaptive thrashold")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(f"/home/pc/Documents/opencv/open-cv project/document img rectification/plot/pipline/pipline_plot{i+1}.png")
    plt.close()
    