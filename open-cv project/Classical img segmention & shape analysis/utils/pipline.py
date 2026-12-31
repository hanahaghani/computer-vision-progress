import cv2 as cv
import numpy as np

def mask_to_bounding_box(img,mask):
    output=img.copy()
    label=np.unique(mask)
    label=label[1:]
    for i in label:
        person_mask=(mask==i).astype(np.uint8)
        x,y,w,h=cv.boundingRect(person_mask)
        cv.rectangle(output,(x,y),(w+x,h+y),(0,255,0),5)

    num=len(label)
    cv.putText(output,f"Persons:{num}",(20,40),cv.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    return output


def find_contours(img,mask):
    output=img.copy()
    label=np.unique(mask)
    label=label[1:]
    for i in label:
        person_mask=(mask==i).astype(np.uint8)
        contours, hierarchy = cv.findContours(
            person_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        
        cv.drawContours(
            output, contours, -1, (0,255,0), thickness=5
        )

    num=len(label)
    cv.putText(output,f"Persons:{num}",(20,40),cv.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    return output
            
def Foreground_extraction(img,mask):
    output=np.zeros_like(img)
    output[mask>0]=img[mask>0]
    return output

def connected_component(img,mask):
    binery_mask=(mask>0).astype(np.uint8)

    num_labels,labels,stats,centroids=cv.connectedComponentsWithStats(binery_mask,connectivity=8)

    output=img.copy()
    for i in range(1,num_labels):
        x,y,w,h,area=stats[i]
        cx,cy=centroids[i]
        
        cv.rectangle(output,(x,y),(x+w,y+h),(0,255,0),5)
        cv.circle(output,(int(cx),int(cy)),10,(0,0,255),-1)

    return output,num_labels-1
    