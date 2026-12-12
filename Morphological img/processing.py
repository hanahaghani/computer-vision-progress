import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

from skimage import data

img=np.zeros((256,256),dtype=np.uint8)
cv.circle(img,(65,65),30,255,-1)
cv.rectangle(img,(130,35),(220,90),255,-1)
cv.circle(img,(75,180),38,255,-1)
cv.circle(img,(75,180),20,0,-1)

cv.imshow("img",img)
cv.waitKey()


def salt_noise(img,amount=0.01):
    noisy=img.copy()
    black_pixels=np.where(img == 0)
    total=len(black_pixels[0])
    number=int(total*amount)

    indices=np.random.choice(total,number,replace=False)

    noisy[black_pixels[0][indices],black_pixels[1][indices]]=255

    return noisy


def peper_noise(img,amount=0.01):
    noisy=img.copy()
    black_pixels=np.where(img == 255)
    total=len(black_pixels[0])
    number=int(total*amount)

    indices=np.random.choice(total,number,replace=False)

    noisy[black_pixels[0][indices],black_pixels[1][indices]]=0

    return noisy


nSimg=salt_noise(img)
cv.imshow("noise salt img",nSimg)
cv.waitKey()

nPimg=peper_noise(img)
cv.imshow("noise peper img",nPimg)
cv.waitKey()

cv.destroyAllWindows()

fig,axes=plt.subplots(1,3,figsize=(12,4))
axes[0].imshow(img,cmap="gray",vmin=0,vmax=255)
axes[0].set_title("org img")

axes[1].imshow(nSimg,cmap="gray",vmin=0,vmax=255)
axes[1].set_title("salt noise")

axes[2].imshow(nPimg,cmap="gray",vmin=0,vmax=255)
axes[2].set_title("peper noise")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig("/home/pc/Documents/computer vision/Morphological img/result.png")
plt.show()

kernel_rect=cv.getStructuringElement(cv.MORPH_RECT,(3,3))
kernel_cross=cv.getStructuringElement(cv.MORPH_CROSS,(5,5))
kernel_ellipse=cv.getStructuringElement(cv.MORPH_ELLIPSE,(9,9))
print(kernel_rect)
print(kernel_cross)
print(kernel_ellipse)

erosion_salt=cv.erode(nSimg,kernel_rect,iterations=1)
dilation_salt=cv.dilate(nSimg,kernel_rect,iterations=1)

erosion_peper=cv.erode(nPimg,kernel_rect,iterations=1)
dilation_peper=cv.dilate(nPimg,kernel_rect,iterations=1)

opening_salt=cv.morphologyEx(nSimg,cv.MORPH_OPEN,kernel_rect)
closing_salt=cv.morphologyEx(nSimg,cv.MORPH_CLOSE,kernel_rect)

opening_peper=cv.morphologyEx(nPimg,cv.MORPH_OPEN,kernel_rect)
closing_peper=cv.morphologyEx(nPimg,cv.MORPH_CLOSE,kernel_rect)

gradient_salt=cv.morphologyEx(nSimg,cv.MORPH_GRADIENT,kernel_rect)
gradient_peper=cv.morphologyEx(nPimg,cv.MORPH_GRADIENT,kernel_rect)

tophat_salt=cv.morphologyEx(nSimg,cv.MORPH_TOPHAT,kernel_rect)
tophat_peper=cv.morphologyEx(nPimg,cv.MORPH_TOPHAT,kernel_rect)

blackhat_salt=cv.morphologyEx(nSimg,cv.MORPH_BLACKHAT,kernel_rect)
blackhat_peper=cv.morphologyEx(nPimg,cv.MORPH_BLACKHAT,kernel_rect)


fig,axes=plt.subplots(4,4,figsize=(9,9))
images=[
    (erosion_salt,"Erosion-salt"),
    (dilation_salt,"Dilation-salt"),
    (erosion_peper,"Erossion-peper"),
    (dilation_peper,"Dilation-peper"),
    (opening_salt,"Opening salt"),
    (closing_salt,"Closing salt"),
    (opening_peper,"Opening peper"),
    (closing_peper,"Closing peper"),
    (tophat_salt,"TopHat salt"),
    (tophat_peper,"TopHat peper"),
    (blackhat_salt,"Black Hat salt"),
    (blackhat_peper,"BlackHat peper"),
    (gradient_salt,"Gradient salt"),
    (gradient_peper,"gradient peper")
]

for ax ,(img,title) in zip(axes.flat,images):
    ax.imshow(img,cmap="gray",vmin=0,vmax=255)
    ax.set_title(title)
    ax.axis("off")
plt.tight_layout()
plt.savefig("/home/pc/Documents/computer vision/Morphological img/result3.png")
plt.show()

def calculate_iou(output,ground_truth):
    intersection=np.logical_and(
        output == 255,
        ground_truth == 255
    ).sum()
    union=np.logical_or(
        output == 255,
        ground_truth == 255
    ).sum()
    return intersection / union if union !=0 else 1 

iou_saltopening=calculate_iou(opening_salt,img)
iou_peperopening=calculate_iou(opening_peper,img)

iou_saltclosing=calculate_iou(closing_salt,img)
iou_peperclosing=calculate_iou(closing_peper,img)

iou_salterosion=calculate_iou(erosion_salt,img)
iou_pepererosion=calculate_iou(erosion_peper,img)

iou_saltdilation=calculate_iou(dilation_salt,img)
iou_peperdilation=calculate_iou(dilation_peper,img)

iou_salttophat=calculate_iou(tophat_salt,img)
iou_pepertophat=calculate_iou(tophat_peper,img)

iou_saltblackhat=calculate_iou(blackhat_salt,img)
iou_peperblackhat=calculate_iou(blackhat_peper,img)

iou_saltgradiant=calculate_iou(gradient_salt,img)
iou_pepergradiant=calculate_iou(gradient_peper,img)

print("opening Salt IOU:",iou_saltopening)
print("opening Peper IOU:",iou_peperopening)

print("iou_salt closing :",iou_saltclosing)
print("iou_peper closing :",iou_peperclosing)

print("iou_salt erosion:",iou_salterosion)
print("iou_peper erosion:",iou_pepererosion)

print("iou_salt dilation:",iou_saltdilation)
print("iou_peper dilation:",iou_peperdilation)

print("iou_salttophat:",iou_salttophat)
print("iou_pepertophat:",iou_pepertophat)

print("iou_saltblackhat:",iou_saltblackhat)
print("iou_peperblackhat:",iou_peperblackhat)

print("iou_salt gradiant:",iou_saltgradiant)
print("iou_peper gradiant:",iou_pepergradiant)


def analyze_components(image, title):

    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(
        image,connectivity=8
    )

    print("\n", title)
    print("Number of components:", num_labels - 1)

    output = cv.cvtColor(image, cv.COLOR_GRAY2BGR)

    for i in range(1, num_labels):

        x = stats[i, cv.CC_STAT_LEFT]
        y = stats[i, cv.CC_STAT_TOP]

        w = stats[i, cv.CC_STAT_WIDTH]
        h = stats[i, cv.CC_STAT_HEIGHT]

        area = stats[i, cv.CC_STAT_AREA]

        cx, cy = centroids[i]

        print(f"\nComponent {i}")
        print("Area:", area)
        print("Centroid:", (cx, cy))
        print("Bounding Box:", (x, y, w, h))

        cv.rectangle(
            output,(x, y),(x + w - 1, y + h - 1),(0, 255, 0),1
        )

        cv.circle(
            output,(int(cx), int(cy)),2,(0, 0, 255),-1
        )

    plt.figure(figsize=(6, 6))
    plt.imshow(cv.cvtColor(output, cv.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

    return num_labels - 1, stats


before_count_salt, before_stats_salt = analyze_components(
    nSimg,"Salt Noise - Before Opening"
)

after_count_salt, after_stats_salt = analyze_components(
    opening_salt,"Salt Noise - After Opening"
)

print("\nSalt Noise Results")
print("Components before:", before_count_salt)
print("Components after:", after_count_salt)
print("Difference:", before_count_salt - after_count_salt)

before_count_pepper, before_stats_pepper = analyze_components(
    nPimg,"Pepper Noise - Before Closing"
)

after_count_pepper, after_stats_pepper = analyze_components(
    closing_peper,"Pepper Noise - After Closing"
)

print("\nPepper Noise Results")
print("Components before:", before_count_pepper)
print("Components after:", after_count_pepper)
print("Difference:", before_count_pepper - after_count_pepper)

def manual_morphology(img, kernel, operation):
    h, w = img.shape
    k = kernel.shape[0]
    p = k // 2

    padded = np.pad(img, p, constant_values=0)
    result = np.zeros_like(img)

    for y in range(h):
        for x in range(w):
            region = padded[y:y+k, x:x+k]
            values = region[kernel == 1]

            if operation == "erosion":
                result[y, x] = 255 if np.all(values == 255) else 0
            elif operation == "dilation":
                result[y, x] = 255 if np.any(values == 255) else 0

    return result

patch=np.array([
    [0,  0,  0,  0,0],
    [0,255,255,255,0],
    [0,255,255,255,0],
    [0,255,255,255,0],
    [0,  0,  0,  0,0,]
],dtype=np.uint8)
kernel=np.ones((3,3),dtype=np.uint8)

eroded=manual_morphology(patch,kernel,"erosion")
dilated=manual_morphology(patch,kernel,"dilation")

cv_eroded=cv.erode(patch,kernel)
cv_dilated=cv.dilate(patch,kernel)
print(np.array_equal(eroded,cv_eroded))
print(np.array_equal(dilated,cv_dilated))