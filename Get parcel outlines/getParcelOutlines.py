zivid_bin = Path(r"C:\Program Files\Zivid\bin")
if zivid_bin.is_dir() and hasattr(os, "add_dll_directory"):
    _zivid_dll_directory = os.add_dll_directory(str(zivid_bin))

import zivid
from zivid.experimental.calibration import estimate_intrinsics


def isOverlap(boundingBoxCorners, allParcelCorners):
    for otherCorners in allParcelCorners:
        if otherCorners is boundingBoxCorners:
            continue
        if cv2.rotatedRectangleIntersection(cv2.minAreaRect(boundingBoxCorners), cv2.minAreaRect(otherCorners))[0] != cv2.INTERSECT_NONE:
            return True, "overlap"
    return False, "no overlap"

def isCloseToSide(depthMap, boundingBoxCorners):
    shape = depthMap.shape

    leftEdgeMargin = 170 
    rightEdgeMargin = 150 
    
    for corner in boundingBoxCorners:
        x, y = corner
        if x < leftEdgeMargin or x > shape[1] - rightEdgeMargin:
            return True

    return False

def isCloseToTopOrBottom(depthMap, boundingBoxCorners):
    shape = depthMap.shape

    edgeMargin = 100
    
    for corner in boundingBoxCorners:
        x, y = corner
        if y < edgeMargin or y > shape[0] - edgeMargin:
            return True

    return False

#bounding box corners er en list med 4 hjørner, hvor hvert hjørne er en tuple med x,y koordinater
def tightenOutline(depthMap, boundingBoxCorners, allParcelCorners):

    #hvis en pakke er halvt ude af frame tegner vi ikke outline
    if (isCloseToTopOrBottom(depthMap, boundingBoxCorners)):
        return None

    #hvis der er overlap, eller vi er tæt på kanten dilater vi ikke
    overlapResult, overlapReason = isOverlap(boundingBoxCorners, allParcelCorners)
    if overlapResult or isCloseToSide(depthMap, boundingBoxCorners):
        dilationRadiusPx = 0
    else:    
        dilationRadiusPx = 30

    thresholdValue = 2

    points = np.array(boundingBoxCorners, dtype=np.int32)
    contour = cv2.convexHull(points.reshape(-1, 1, 2))
    mask = np.zeros(depthMap.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, contour, 255)

    kernelSize = 2 * dilationRadiusPx + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernelSize, kernelSize))
    mask = cv2.dilate(mask, kernel, iterations=1)

    aboveThreshold = np.isfinite(depthMap) & (depthMap > thresholdValue)
    parcelMask = (aboveThreshold & (mask > 0)).astype(np.uint8) * 255
    contours, _ = cv2.findContours(parcelMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None

    biggestContour = max(contours, key=cv2.contourArea)
    return biggestContour

def getAllOutlines(depthMap, allParcelCorners):
    outlines = []
    overlapStatuses = []
    for corners in allParcelCorners:
        _, overlapReason = isOverlap(corners, allParcelCorners)
        outline = tightenOutline(depthMap, corners, allParcelCorners)
        outlines.append(outline)
        overlapStatuses.append(overlapReason)
    return outlines, overlapStatuses