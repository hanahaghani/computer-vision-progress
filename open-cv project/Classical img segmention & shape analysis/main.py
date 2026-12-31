import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import glob

from utils.pipline import mask_to_bounding_box,find_contours,Foreground_extraction,connected_component
from utils.segmentation import threshold_segmentation,adaptive_threshold,color_segmentation,edge_segmentation

image_dir = "/home/pc/Documents/computer vision /open-cv project /Classical img segmention & shape analysis/data/PNGImages"
mask_dir = "/home/pc/Documents/computer vision /open-cv project /Classical img segmention & shape analysis/data/PedMasks"


image_paths = sorted(glob.glob(image_dir + "/*.png"))

print("Number of images:", len(image_paths))


image_path = image_paths[168]
image = cv.imread(image_path)


mask_path = mask_dir + "/"+image_path.split("/")[-1].replace(".png", "_mask.png")

mask = cv.imread(mask_path, cv.IMREAD_UNCHANGED)


print("Image shape:", image.shape)
print("Mask shape:", mask.shape)

#plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(mask)
plt.title("Ground Truth Mask")
plt.axis("off")

plt.tight_layout()
plt.savefig("/home/pc/Documents/computer vision /open-cv project /Classical img segmention & shape analysis/plot/plot1.png")
plt.close()

#import data $ pipline
for i in range(len(image_paths)):

    image_path = image_paths[i]
    image = cv.imread(image_path)

    mask_path = mask_dir + "/"+image_path.split("/")[-1].replace(".png", "_mask.png")
    mask = cv.imread(mask_path, cv.IMREAD_UNCHANGED)

    #pipline 1
    bounding_box=mask_to_bounding_box(image,mask)
    bounding_box=cv.cvtColor(bounding_box,cv.COLOR_BGR2RGB)

    #pipline 2
    contours=find_contours(image,mask)
    contours=cv.cvtColor(contours,cv.COLOR_BGR2RGB)

    #pipline 3
    foreground=Foreground_extraction(image,mask)
    foreground=cv.cvtColor(foreground,cv.COLOR_BGR2RGB)

    #pipline 4
    component,n_label=connected_component(image,mask)
    component=cv.cvtColor(component,cv.COLOR_BGR2RGB)

    #plot
    plt.figure(figsize=(20, 15))

    plt.subplot(2, 3, 1)
    plt.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(mask)
    plt.title("Ground Truth Mask")
    plt.axis("off")
    
    plt.subplot(2, 3, 3)
    plt.imshow(bounding_box)
    plt.title("bounding box with mask")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(contours)
    plt.title("find contours with mask")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(foreground)
    plt.title("foreground with mask")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(component)
    plt.title("connected component with mask")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(f"/home/pc/Documents/computer vision /open-cv project /Classical img segmention & shape analysis/plot/piplines/pipline_plot{i+1}.png")
    plt.close()


    #segmentation 1
    threshold=threshold_segmentation(image)

    #segmentation 2
    adaptive=adaptive_threshold(image)

    #segmentation 3
    color=color_segmentation(image)

    #segmentation 4
    edge=edge_segmentation(image)

    #plot
    plt.figure(figsize=(20, 15))

    plt.subplot(2, 3, 1)
    plt.imshow(cv.cvtColor(image, cv.COLOR_BGR2RGB))
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.imshow(mask)
    plt.title("Ground Truth Mask")
    plt.axis("off")
    
    plt.subplot(2, 3, 3)
    plt.imshow(threshold,cmap="gray",vmin=0,vmax=255)
    plt.title("threshod")
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.imshow(adaptive,cmap="gray",vmin=0,vmax=255)
    plt.title("adaptive threshold")
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.imshow(color)
    plt.title("color segmentation")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.imshow(edge,cmap="gray",vmin=0,vmax=255)
    plt.title("edge segmentation")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(f"/home/pc/Documents/computer vision /open-cv project /Classical img segmention & shape analysis/plot/segmentation/segmentation_plot{i+1}.png")
    plt.close()

