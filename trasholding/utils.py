import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

def piplineA(img,polarity,savepath="/home/pc/Documents/computer vision/trasholding/plot/plot_hist.png"):
    if polarity=="bright":
            threshold_type=cv.THRESH_BINARY+ cv.THRESH_OTSU
    elif polarity=="dark":
        threshold_type=cv.THRESH_BINARY_INV+ cv.THRESH_OTSU
    else:
            raise ValueError("polarity must be 'bright' or 'dark'")
    threshold,mask=cv.threshold(img,0,255,threshold_type)
        
    hist=cv.calcHist([img],[0],None,[256],[0,256])
    plt.figure(figsize=(8,4))
    plt.plot(hist)
    plt.axvline(threshold,color="red",linestyle="--",label=f"Otsu Thershold = {threshold}")
    plt.title("Img Histogram")
    plt.xlabel("Pixel Intensity")
    plt.ylabel("Num op pixle")
    plt.savefig(savepath)
    plt.show()


    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3))
    mask=cv.morphologyEx(mask,cv.MORPH_OPEN,kernel)

    return mask

def piplineB(img, polarity, block_size=21, C=5):

    if polarity == "bright":
        threshold_type = cv.THRESH_BINARY
    elif polarity == "dark":
        threshold_type = cv.THRESH_BINARY_INV
    else:
        raise ValueError("polarity must be 'bright' or 'dark'")

    if block_size <= 1 or block_size % 2 == 0:
        raise ValueError("block_size must be odd and greater than 1")

    mask = cv.adaptiveThreshold(
        img,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,threshold_type,block_size,C
    )

    kernel = cv.getStructuringElement(
        cv.MORPH_CROSS, (3, 3)
    )

    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_ERODE, kernel)

    contours, hierarchy = cv.findContours(
        mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )

    result = np.zeros_like(mask)
    cv.drawContours(
        result, contours, -1, 255, thickness=cv.FILLED
    )

    return result

def piplineC(img,polarity,threshold=150):
    if polarity=="bright":
        threshold_type=cv.THRESH_BINARY
    elif polarity=="dark":
        threshold_type=cv.THRESH_BINARY_INV
    else:
        raise ValueError("polarity must be 'bright' or 'dark'")
    _,mask=cv.threshold(img,threshold,255,threshold_type)

        
    return mask

def find_best_fixed_threshold(images, masks, polarity):

    thresholds = range(50, 221, 5)
    results = {}

    for threshold in thresholds:

        ious = []

        for img, gt_mask in zip(images, masks):

            prediction = piplineC(img, polarity, threshold)

            iou = calculate_iou(prediction, gt_mask)
            ious.append(iou)

        results[threshold] = np.mean(ious)

    best_threshold = max(results, key=results.get)

    return best_threshold, results

def draw_components(img, num_labels, labels, stats, centroids):

    output = cv.cvtColor(img, cv.COLOR_GRAY2BGR)

    component_count = num_labels - 1

    for i in range(1, num_labels):

        x, y, w, h, area = stats[i]
        cx, cy = centroids[i]

        cv.rectangle(
            output,(x, y),(x + w, y + h),(0, 255, 0),2
        )

        cv.circle(
            output,(int(cx), int(cy)),3,(0, 0, 255),-1
        )

        cv.putText(
            output,f"ID:{i} Area:{area}",(x, max(y - 5, 10)),cv.FONT_HERSHEY_SIMPLEX,0.4,(255, 0, 0),1
        )

    return output, component_count

def estimate_polarity(img):

    background = cv.GaussianBlur(img, (101, 101), 0)

    img_float = img.astype(np.float32)
    background_float = background.astype(np.float32)

    difference = img_float - background_float

    positive = difference[difference > 0]
    negative = -difference[difference < 0]

    positive_strength = np.percentile(positive, 99)
    negative_strength = np.percentile(negative, 99)

    if positive_strength > negative_strength:
        polarity = "bright"
    else:
        polarity = "dark"

    return polarity, positive_strength, negative_strength

def calculate_iou(output,ground_truth):
    intersection=np.logical_and(
        output == 255,
        ground_truth == 255
    ).sum()
    union=np.logical_or(
        output == 255,
        ground_truth == 255
    ).sum()
    if union ==0:
        return 1.0
    return intersection / union 


def connected_componenet(mask):
    num_labels,labels,stats,centroids=cv.connectedComponentsWithStats(mask,connectivity=8)
    return num_labels,labels,stats,centroids