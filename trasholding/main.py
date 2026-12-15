import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
from utils import  piplineA,piplineB,piplineC,calculate_iou,connected_componenet,find_best_fixed_threshold,draw_components,extract_rois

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
        x, y = rng.integers(40, 210, 2)
        cv.circle(shadow, (x,y), 50, 1, -1)

        shadow = cv.GaussianBlur(shadow, (51, 51), 0)

        alfa=0.1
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
test_indices = []
for i in range(5):
    start = i * 10

    val_img.extend(blur_img[start:start+6])
    val_mask.extend(masks[start:start+6])
    val_indices.extend(range(start, start+6))

    test_img.extend(blur_img[start+6:start+10])
    test_mask.extend(masks[start+6:start+10])
    test_indices.extend(range(start+6,start+10))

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

#---------
ADAPTIVE_BLOCK_SIZE = 21
ADAPTIVE_C = 5

print("\nAdaptive Threshold Parameters")
print("Block Size:", ADAPTIVE_BLOCK_SIZE)
print("C:", ADAPTIVE_C)

best_bright, bright_results = find_best_fixed_threshold(
    val_img, val_mask, "bright"
)

best_dark, dark_results = find_best_fixed_threshold(
    val_img, val_mask, "dark"
)

print("\nFixed Threshold Optimization")
print("Best Bright Threshold:", best_bright)
print("Best Bright IoU:", bright_results[best_bright])

print("Best Dark Threshold:", best_dark)
print("Best Dark IoU:", dark_results[best_dark])

pipelines = ["A", "B", "C"]
polarities = ["bright", "dark"]

all_results = {}

for pipeline in pipelines:

    for polarity in polarities:

        ious = []

        print(f"\nPipeline {pipeline} | Polarity: {polarity}")

        for index, (img, mask) in enumerate(zip(val_img, val_mask)):

            original_index = val_indices[index]

            if pipeline == "A":
                path=(f"/home/pc/Documents/computer vision/trasholding/plot/piplineA/hist_plot/{polarity}_plot_hist{original_index+1}.png")
                thresh = piplineA(img,polarity,path)

            elif pipeline == "B":

                thresh = piplineB(
                    img,polarity,ADAPTIVE_BLOCK_SIZE,ADAPTIVE_C
                )

            else:

                selected_threshold = (
                    best_bright if polarity == "bright"
                    else best_dark
                )

                thresh = piplineC(
                    img,polarity,selected_threshold
                )

            iou = calculate_iou(thresh, mask)
            ious.append(iou)

            num_labels, labels, stats, centroids = (
                connected_componenet(thresh)
            )


            original_img = imgs[original_index]

            roi_path = (
                f"/home/pc/Documents/computer vision/trasholding/plot/pipline{pipeline}/ROI"
            )

            extract_rois(original_img, stats, roi_path,original_index,polarity)

            component_img, component_count = draw_components(
                img,num_labels,labels,stats,centroids
            )

            plt.figure(figsize=(6, 6))
            plt.imshow(cv.cvtColor(
                component_img, cv.COLOR_BGR2RGB
            ))
            plt.title(
                f"Pipeline {pipeline} - {polarity} - Components"
            )
            plt.axis("off")

            plt.savefig(
                f"/home/pc/Documents/computer vision/trasholding/plot/pipline{pipeline}/component/{polarity}_{original_index+1}.png"
            )
            plt.close()

            print(
                f"Image: {original_index+1} | "
                f"IoU: {iou:.4f} | "
                f"Components: {component_count}"
            )

            plt.figure(figsize=(12, 4))

            plt.subplot(1, 3, 1)
            plt.imshow(img, cmap="gray")
            plt.title("Original Image")
            plt.axis("off")

            plt.subplot(1, 3, 2)
            plt.imshow(thresh, cmap="gray")
            plt.title(f"Pipeline {pipeline} - {polarity}")
            plt.axis("off")

            plt.subplot(1, 3, 3)
            plt.imshow(mask, cmap="gray")
            plt.title("Ground Truth")
            plt.axis("off")

            plt.savefig(
                f"/home/pc/Documents/computer vision/trasholding/plot/pipline{pipeline}/{polarity}_{original_index+1}.png"
            )
            plt.close()

        mean_iou = np.mean(ious)

        all_results[(pipeline, polarity)] = mean_iou

        print(
            f"Pipeline {pipeline} | {polarity} | "
            f"Mean IoU: {mean_iou:.4f}"
        )


test_results = {}

for pipeline in pipelines:

    for polarity in polarities:
        for index, (img, mask) in enumerate(zip(test_img, test_mask)):

            original_index = test_indices[index]
            test_ious = []

            print(f"\nTEST | Pipeline {pipeline} | {polarity}")

            for img, mask in zip(test_img, test_mask):

                if pipeline == "A":
                    path=(f"/home/pc/Documents/computer vision/trasholding/plot/piplineA/hist_plot/test_{polarity}_plot_hist{original_index+1}.png")
                    thresh = piplineA(img, polarity, path)

                elif pipeline == "B":

                    thresh = piplineB(
                        img, polarity,ADAPTIVE_BLOCK_SIZE,ADAPTIVE_C
                        )

                else:

                    selected_threshold = (
                        best_bright if polarity == "bright"
                        else best_dark
                    )

                    thresh = piplineC(
                        img, polarity, selected_threshold
                    )

                iou = calculate_iou(thresh, mask)
                test_ious.append(iou)

            mean_iou = np.mean(test_ious)

            test_results[(pipeline, polarity)] = mean_iou

            print(f"Test Mean IoU: {mean_iou:.4f}")


labels = [
    f"{pipeline}-{polarity}"
    for pipeline in pipelines
    for polarity in polarities
]

values = [
    all_results[(pipeline, polarity)]
    for pipeline in pipelines
    for polarity in polarities
]

plt.figure(figsize=(10, 5))
plt.bar(labels, values)

plt.ylabel("Mean IoU")
plt.title("Pipeline and Polarity Comparison")
plt.ylim(0, 1)

plt.savefig(
    "/home/pc/Documents/computer vision/trasholding/plot/iou_comparison_plot.png"
)

plt.close()

print("\nFINAL RESULTS")

for pipeline in pipelines:
    for polarity in polarities:

        val_score = all_results[(pipeline, polarity)]
        test_score = test_results[(pipeline, polarity)]

        print(
            f"{pipeline} | {polarity} | "
            f"Validation: {val_score:.4f} | "
            f"Test: {test_score:.4f}"
        )