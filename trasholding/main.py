import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from utils import piplineA,piplineB,piplineC,calculate_iou,connected_componenet ,analyze_contrast

rng=np.random.default_rng(42)
for i in range(50):
    mask = np.zeros((256, 256), dtype=np.uint8)

    if i >= 40:
        cv.circle(mask, (90, 128), 30, 255, -1)
        cv.rectangle(mask, (118, 108), (185, 148), 255, -1)

    else:
        x, y = rng.integers(40, 210, 2)
        cv.circle(mask, (x, y), 25, 255, -1)

        x, y = rng.integers(20, 150, 2)
        cv.rectangle(mask, (x, y), (x+60, y+50), 255, -1)

    if i % 2 == 0:
        object_value = 200
    else:
        object_value = 50

    background_value = 150

    image = np.where(
        mask == 255,object_value,background_value
    ).astype(np.float32)

    if 10 <= i < 20 or i >= 30:

        gradient = np.tile(
            np.linspace(-30, 30, 256),(256, 1)
        )

        image += gradient

    if 20 <= i < 50:

        shadow = np.zeros((256, 256), dtype=np.float32)
        x, y = rng.integers(40, 210, 2)
        cv.circle(shadow, (x,y), 50, 1, -1)

        shadow = cv.GaussianBlur(shadow, (51, 51), 0)

        alfa=0.19
        image=image.astype(np.float32)
        image -= shadow*alfa*background_value

    noise = rng.normal(0, 8, (256, 256))
    image += noise

    image = np.clip(image, 0, 255).astype(np.uint8)

    cv.imwrite(f"/home/pc/Documents/computer vision/trasholding/data/img/img_{i+1}.png", image)
    cv.imwrite(f"/home/pc/Documents/computer vision/trasholding/data/mask/mask_{i+1}.png", mask)

print("Dataset created!")


#loading img & mask
imgs=[]
masks=[]

for i in range(50):
    img=cv.imread(f"/home/pc/Documents/computer vision/trasholding/data/img/img_{i+1}.png",cv.IMREAD_GRAYSCALE)
    
    mask=cv.imread(f"/home/pc/Documents/computer vision/trasholding/data/mask/mask_{i+1}.png",cv.IMREAD_GRAYSCALE)

    imgs.append(img)
    masks.append(mask)

print(len(masks))
print(len(imgs))
print(imgs[0].shape)
print(masks[0].shape)

for i in range(len(imgs)):
    if imgs[i] is None or masks[i] is None:
        print("missing data at :" ,i)

print(imgs[0].dtype)
print(masks[0].dtype)
print(imgs[0].min(),imgs[0].max())
print(masks[0].min(),masks[0].max())

print(np.unique(masks[0]))

print("Mean :" , np.mean(imgs[0]))
print("Standard Deviation :" , np.std(imgs[0]))

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(imgs[1],cmap="gray")
plt.title("Original Img")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(masks[1],cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.savefig("/home/pc/Documents/computer vision/trasholding/plot/plot.png")
plt.close()

blur_img=[
    cv.GaussianBlur(img,(5,5),0)
    for img in imgs    
]

val_img = []
val_mask = []
val_indices = []
test_img = []
test_mask = []
for i in range(5):
    start = i * 10

    val_img.extend(blur_img[start:start+6])
    val_mask.extend(masks[start:start+6])
    val_indices.extend(range(start, start+6))

    test_img.extend(blur_img[start+6:start+10])
    test_mask.extend(masks[start+6:start+10])
    test_indices = range(start+6, start+10)

print(len(val_img), len(val_mask), len(val_indices))
print(val_indices)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.imshow(blur_img[1],cmap="gray")
plt.title("Original Img")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(masks[1],cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.savefig("/home/pc/Documents/computer vision/trasholding/plot/plot1.png")
plt.close()

print("pipline A :")
iouA=[]
for index, (img, mask) in enumerate(zip(val_img, val_mask)):

    original_index = val_indices[index]
    object_mean, background_mean, contrast = analyze_contrast(img, mask)

    polarity="bright" if contrast >0 else "dark"

    thresh = piplineA(img, polarity)

    iou = calculate_iou(thresh, mask)
    iouA.append(iou)

    num_labels,labels,stats,centroids=connected_componenet(thresh)
    print("Number of components:",num_labels-1)

    plt.figure(figsize=(6,6))
    plt.imshow(labels,cmap="nipy_spectral")
    plt.title(f"connected components A {original_index +1}")
    plt.axis("off")
    plt.savefig(f"/home/pc/Documents/computer vision/trasholding/plot/piplineA/component/componentA_plot{original_index+1}.png")
    plt.close()

    print(
        f"Image {original_index + 1} | "
        f"Polarity: {polarity}"
    )
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")

    plt.subplot(1, 3, 2)
    plt.imshow(thresh, cmap="gray")
    plt.title(f"Pipeline A ")

    plt.subplot(1, 3, 3)
    plt.imshow(mask, cmap="gray")
    plt.title("Ground Truth")

    plt.savefig(f"/home/pc/Documents/computer vision/trasholding/plot/piplineA/tresh_binery{original_index + 1}.png")
    plt.close()

print("pipline B :")
iouB=[]
for index, (img, mask) in enumerate(zip(val_img, val_mask)):
    original_index = val_indices[index]

    object_mean, background_mean, contrast = analyze_contrast(img, mask)

    polarity="bright" if contrast >0 else "dark"

    thresh = piplineB(img, polarity)

    iou = calculate_iou(thresh, mask)
    iouB.append(iou)

    num_labels,labels,stats,centroids=connected_componenet(thresh)
    print("Number of components:",num_labels-1)

    plt.figure(figsize=(6,6))
    plt.imshow(labels,cmap="nipy_spectral")
    plt.title(f"connected components B {original_index +1}")
    plt.axis("off")
    plt.savefig(f"/home/pc/Documents/computer vision/trasholding/plot/piplineB/component/componentB_plot{original_index+1}.png")
    plt.close()

    print(
        f"Image {original_index + 1} | "
        f"Polarity: {polarity} "
    )
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")

    plt.subplot(1, 3, 2)
    plt.imshow(thresh, cmap="gray")
    plt.title(f"Pipeline B ")

    plt.subplot(1, 3, 3)
    plt.imshow(mask, cmap="gray")
    plt.title("Ground Truth")

    plt.savefig(f"/home/pc/Documents/computer vision/trasholding/plot/piplineB/tresh_binery{original_index + 1}.png")
    plt.close()

print("Pipeline C:")
iouC=[]
for index, (img, mask) in enumerate(zip(val_img, val_mask)):

    original_index = val_indices[index]

    object_mean, background_mean, contrast = analyze_contrast(img, mask)

    polarity="bright" if contrast >0 else "dark"

    thresh = piplineC(img, polarity)

    iou = calculate_iou(thresh, mask)
    iouC.append(iou)

    num_labels,labels,stats,centroids=connected_componenet(thresh)
    print("Number of components:",num_labels-1)

    plt.figure(figsize=(6,6))
    plt.imshow(labels,cmap="nipy_spectral")
    plt.title(f"connected components C {original_index +1}")
    plt.axis("off")
    plt.savefig(f"/home/pc/Documents/computer vision/trasholding/plot/piplineC/component/componentC_plot{original_index+1}.png")
    plt.close()

    print(
        f"Image {original_index + 1} | "
        f"Polarity: {polarity} "
    )

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original Image")

    plt.subplot(1, 3, 2)
    plt.imshow(thresh, cmap="gray")
    plt.title(f"Pipeline C - {polarity}")

    plt.subplot(1, 3, 3)
    plt.imshow(mask, cmap="gray")
    plt.title("Ground Truth")

    plt.savefig(f"/home/pc/Documents/computer vision/trasholding/plot/piplineC/tresh_binery{original_index + 1}.png")
    plt.close()

mean_A = np.mean(iouA)
mean_B = np.mean(iouB)
mean_C = np.mean(iouC)

print("Pipeline A:", mean_A)
print("Pipeline B:", mean_B)
print("Pipeline C:", mean_C)

piplines=["piplineA","piplineB","piplineC"]
mean_ious=[mean_A,mean_B,mean_C]
plt.figure(figsize=(8,5))
plt.bar(piplines,mean_ious,color="red")
plt.ylabel("Mean IOU")
plt.title("Mean IOU Comparison")
plt.ylim(0,1)
plt.savefig("/home/pc/Documents/computer vision/trasholding/plot/iou_comparison_plot.png")
plt.close()


