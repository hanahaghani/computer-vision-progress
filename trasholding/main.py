import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt


#make img & mask
for i in range(50):
    mask=np.zeros((256,256),dtype=np.uint8)

    x,y=np.random.randint(40,210,2)
    cv.circle(mask,(x,y),25,255,-1)

    x,y=np.random.randint(20,150,2)
    cv.rectangle(mask,(x,y),(x+60,y+50),255,-1)

    img=np.where(mask==255,200,40).astype(np.uint8)

    noise=np.random.normal(0,10,(256,256))
    img=np.clip(img+noise,0,255).astype(np.uint8)

    cv.imwrite(f"/home/pc/Documents/computer vision/trasholding/data/img/img_{i+1}.png",img)
    cv.imwrite(f"/home/pc/Documents/computer vision/trasholding/data/mask/mask_{i+1}.png",mask)

print("Dataset Created!")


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
plt.imshow(imgs[0],cmap="gray")
plt.title("Original Img")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(masks[0],cmap="gray")
plt.title("Ground Truth Mask")
plt.axis("off")

plt.savefig("/home/pc/Documents/computer vision/trasholding/plot.png")
plt.show()
