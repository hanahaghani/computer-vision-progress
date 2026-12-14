import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from utils import piplineA,piplineB,piplineC,calculate_iou,get_polarity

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

    background_value = 120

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

        cv.circle(shadow, (130, 120), 50, 50, -1)

        shadow = cv.GaussianBlur(shadow, (51, 51), 0)

        image -= shadow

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
plt.show()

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
plt.show()

print("pipline A :")

for index, (img, mask) in enumerate(zip(val_img, val_mask)):

    original_index = val_indices[index]
    polarity = get_polarity(original_index)

    thresh = piplineA(img, polarity)

    iou = calculate_iou(thresh, mask)

    print(
        f"Image {original_index + 1} | "
        f"Polarity: {polarity} | IoU: {iou:.4f}"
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

for index, (img, mask) in enumerate(zip(val_img, val_mask)):
    original_index = val_indices[index]

    polarity = get_polarity(original_index)

    thresh = piplineB(img, polarity)

    iou = calculate_iou(thresh, mask)

    print(
        f"Image {original_index + 1} | "
        f"Polarity: {polarity} | IoU: {iou:.4f}"
    )



    if polarity=="bright":
            kernel=cv.getStructuringElement(cv.MORPH_RECT,(5,5))
    
            raw_mask = mask.copy()
    
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
            after_close = mask.copy()
    
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
            after_open = mask.copy()
    
            mask = cv.morphologyEx(mask, cv.MORPH_ERODE, kernel)
            final_mask = mask.copy()

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 4, 1)
    plt.imshow(raw_mask, cmap="gray")
    plt.title("Raw Adaptive")

    plt.subplot(1, 4, 2)
    plt.imshow(after_close, cmap="gray")
    plt.title("After Closing")

    plt.subplot(1, 4, 3)
    plt.imshow(after_open, cmap="gray")
    plt.title("After Opening")

    plt.subplot(1, 4, 4)
    plt.imshow(final_mask, cmap="gray")
    plt.title("Final Mask")
    plt.savefig("/home/pc/Documents/computer vision/trasholding/plot/plot-piplineB.png")
    plt.show()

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

for index, (img, mask) in enumerate(zip(val_img, val_mask)):

    original_index = val_indices[index]

    polarity = get_polarity(original_index)

    thresh = piplineC(img, polarity)

    iou = calculate_iou(thresh, mask)

    print(
        f"Image {original_index + 1} | "
        f"Polarity: {polarity} | IoU: {iou:.4f}"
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
