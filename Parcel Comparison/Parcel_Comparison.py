import numpy as np
from scipy.optimize import linear_sum_assignment


class Label:
    dimension1Weight = 1.0
    dimension2Weight = 1.0
    placementWeight = 1.0
    orientationWeight = 1.0
    colorWeight = 1.0
    inkPercentageWeight = 1.0

    dimension1MaxDeviation = 0.05
    dimension2MaxDeviation = 0.05
    placementMaxDeviation = 5.0
    orientationMaxDeviation = 0.05
    colorMaxDeviation = 5.0
    inkPercentageMaxDeviation = 0.05

    #size er en liste af d1,d2
    #color er en liste af L, a, b
    #orientation er en vinkel mellem pakke og label
    #position er et x og y, vi skal have lavet noget så den er rotation tolerant

    def __init__(self, size, placement, orientation, color, inkPercentage):
        self.size = size
        self.placement = placement
        self.orientation = orientation
        self.color = color
        self.inkPercentage = inkPercentage

    @staticmethod
    def compareLabels(label1, label2):        

        #finder deviations
        orientationDeviation   = Parcel.getFeatureDeviation(label1.orientation, label2.orientation)
        dimensions1Deviation   = Parcel.getFeatureDeviation(max(label1.size), max(label2.size))
        dimensions2Deviation   = Parcel.getFeatureDeviation(min(label1.size), min(label2.size))
        inkPercentageDeviation = Parcel.getFeatureDeviation(label1.inkPercentage, label2.inkPercentage)

        L1, L2 = label1.color[0], label2.color[0]
        a1, a2 = label1.color[1], label2.color[1]
        b1, b2 = label1.color[2], label2.color[2]
        colorDeltaE = np.sqrt((L1-L2)**2 + (a1-a2)**2 + (b1-b2)**2)
        colorDeviation = colorDeltaE

        x1, x2 = label1.placement[0], label2.placement[0]
        y1, y2 = label1.placement[1], label2.placement[1]
        placementDeviation = np.sqrt((x1-x2)**2 + (y1-y2)**2)

        #finder simularities
        orientationSimularity      = Parcel.getFeatureSimularity(orientationDeviation ,  Label.orientationMaxDeviation   )
        dimensions1Simularity = Parcel.getFeatureSimularity(dimensions1Deviation,        Label.dimension1MaxDeviation   )
        dimensions2Simularity = Parcel.getFeatureSimularity(dimensions2Deviation,        Label.dimension2MaxDeviation    )
        inkPercentageSimularity  = Parcel.getFeatureSimularity(inkPercentageDeviation ,  Label.inkPercentageMaxDeviation  )
        colorSimularity       = Parcel.getFeatureSimularity(colorDeviation      ,        Label.colorMaxDeviation        )
        placementSimularity       = Parcel.getFeatureSimularity(placementDeviation      , Label.placementMaxDeviation)

        #calculating final label confidence
        confidence = (orientationSimularity**Label.orientationWeight * 
                      dimensions1Simularity**Label.dimension1Weight * 
                      dimensions2Simularity**Label.dimension2Weight * 
                      inkPercentageSimularity**Label.inkPercentageWeight * 
                      colorSimularity**Label.colorWeight * 
                      placementSimularity**Label.placementWeight)
        return confidence

class Barcode:
    dimension1Weight = 1.0
    dimension2Weight = 1.0
    placementWeight = 1.0
    orientationWeight = 1.0

    dimension1MaxDeviation = 0.05
    dimension2MaxDeviation = 0.05
    placementMaxDeviation = 5.0
    orientationMaxDeviation = 0.05

    def __init__(self, size, placement, orientation, decoded = "blank"):
        self.size = size
        self.placement = placement
        self.orientation = orientation
        self.decoded = decoded

    @staticmethod
    def compareBarcodes(barcode1, barcode2):        

        #finder deviations
        orientationDeviation   = Parcel.getFeatureDeviation(barcode1.orientation, barcode2.orientation)
        dimensions1Deviation   = Parcel.getFeatureDeviation(max(barcode1.size), max(barcode2.size))
        dimensions2Deviation   = Parcel.getFeatureDeviation(min(barcode1.size), min(barcode2.size))

        x1, x2 = barcode1.placement[0], barcode2.placement[0]
        y1, y2 = barcode1.placement[1], barcode2.placement[1]
        placementDeviation = np.sqrt((x1-x2)**2 + (y1-y2)**2)

        #finder simularities
        orientationSimularity      = Parcel.getFeatureSimularity(orientationDeviation ,  Barcode.orientationMaxDeviation   )
        dimensions1Simularity = Parcel.getFeatureSimularity(dimensions1Deviation,        Barcode.dimension1MaxDeviation   )
        dimensions2Simularity = Parcel.getFeatureSimularity(dimensions2Deviation,        Barcode.dimension2MaxDeviation    )
        placementSimularity       = Parcel.getFeatureSimularity(placementDeviation      , Barcode.placementMaxDeviation)

        #calculating final Barcode confidence
        confidence = (orientationSimularity**Barcode.orientationWeight * 
                      dimensions1Simularity**Barcode.dimension1Weight * 
                      dimensions2Simularity**Barcode.dimension2Weight * 
                      placementSimularity**Barcode.placementWeight)
        return confidence

class Parcel:
    volumeWeight = 1.0
    dimension1Weight = 1.0
    dimension2Weight = 1.0
    dimension3Weight = 1.0
    squarenessWeight = 1.0
    colorWeight = 1.0

    volumeMaxDeviation = 0.05
    boundingCubeDimension1MaxDeviation = 0.05
    boundingCubeDimension2MaxDeviation = 0.05
    boundingCubeDimension3MaxDeviation = 0.05
    squarenessMaxDeviation = 0.05
    colorMaxDeviation = 5.0

    minParcelCycleTime = 100 #i sekunder SKAL TUNES. siger instant no match hvis en pakke ses hurtigere end denne tid
    gracePeriod = 8 #hvor mange sekunder vi må se pakken igen. Så når vi tager 2 billeder lige efter hinanden og samme pakke er på at det ikke fucker
    #skal måske også have noget alla "hvis pakken kommer inden for kort tid af mincycletime får den et confidence boost"


    #labels og barcodes er tænkt som en liste af label/barcode objekter. 
    #BoundingCube er en liste af d1,d2,d3
    #color er en liste af L, a, b
    #timestamp er tænkt som et python datetime.datetime object, hvilket gerne skulle være hvad en frame retunerer når man caller frame.info.time_stamp
    def __init__(self, volume, boundingCube, squareness, color, timestamp, labels, barcodes):
        self.volume = volume
        self.boundingCube = boundingCube
        self.squareness = squareness
        self.color = color
        self.timestamp = timestamp
        self.labels = labels
        self.barcodes = barcodes
        self.numberOfLabels = len(self.labels)
        self.numberOfBarcodes = len(self.barcodes)

    #helper function
    @staticmethod
    def getFeatureDeviation(feature1, feature2):
        featureMean = (abs(feature1) + abs(feature2)) / 2
        if featureMean == 0:
            return 0.0

        featureDeviation = abs(feature1 - feature2) / featureMean
        return featureDeviation

    #helper function
    @staticmethod
    def getFeatureSimularity(deviation, maxDeviation):
        simularity = np.exp(-(deviation ** 2) / (2 * maxDeviation ** 2))
        return simularity

    #helper function. Bruger "hungarian algorithm" til at finde de bedste label/barcodes matches
    @staticmethod
    def getBestOneToOneConfidences(items1, items2, compareFunction):
        if not items1 or not items2:
            return []

        scores = np.array([
            [compareFunction(item1, item2) for item2 in items2]
            for item1 in items1
        ])

        rowIndices, columnIndices = linear_sum_assignment(-scores)
        return scores[rowIndices, columnIndices].tolist()

    @staticmethod
    def compareParcelTimestamps(parcel1, parcel2):
        timeDifference = abs((parcel1.timestamp - parcel2.timestamp).total_seconds())
        if (timeDifference<Parcel.minParcelCycleTime and timeDifference>Parcel.gracePeriod):
            return "no match"
        else:
            return "unknown"

    #retunere "match" hvis begge decoded barcodes er ens, retunerer "no match" hvis begge decoded er forskellige, retunerer "unknown" hvis kun 1 eller 0 pakker har en decoded
    @staticmethod
    def compareParcelBarcodes(parcel1, parcel2):
        result = "unknown"

        #checking decoded barcodes.
        for barcode1 in parcel1.barcodes:
            for barcode2 in parcel2.barcodes:
                if (barcode1.decoded == barcode2.decoded and barcode1.decoded != "blank"):
                    result = "match"
                if (barcode1.decoded != barcode2.decoded and barcode1.decoded != "blank" and barcode2.decoded != "blank"):
                    result = "no match"
        return result

    @staticmethod
    def compareParcelUniversalFeatures(parcel1, parcel2):

        #comparing universal features
        #calculating deviations
        volumeDeviation      = Parcel.getFeatureDeviation(parcel1.volume, parcel2.volume)
        dimensions1Deviation = Parcel.getFeatureDeviation(parcel1.boundingCube[0], parcel2.boundingCube[0])
        dimensions2Deviation = Parcel.getFeatureDeviation(parcel1.boundingCube[1], parcel2.boundingCube[1])
        dimensions3Deviation = Parcel.getFeatureDeviation(parcel1.boundingCube[2], parcel2.boundingCube[2])
        squarenessDeviation  = Parcel.getFeatureDeviation(parcel1.squareness, parcel2.squareness)

        L1, L2 = parcel1.color[0], parcel2.color[0]
        a1, a2 = parcel1.color[1], parcel2.color[1]
        b1, b2 = parcel1.color[2], parcel2.color[2]
        colorDeltaE = np.sqrt((L1-L2)**2 + (a1-a2)**2 + (b1-b2)**2)
        colorDeviation = colorDeltaE

        #calculating simularities
        volumeSimularity      = Parcel.getFeatureSimularity(volumeDeviation     , Parcel.volumeMaxDeviation                )
        dimensions1Simularity = Parcel.getFeatureSimularity(dimensions1Deviation, Parcel.boundingCubeDimension1MaxDeviation)
        dimensions2Simularity = Parcel.getFeatureSimularity(dimensions2Deviation, Parcel.boundingCubeDimension2MaxDeviation)
        dimensions3Simularity = Parcel.getFeatureSimularity(dimensions3Deviation, Parcel.boundingCubeDimension3MaxDeviation)
        squarenessSimularity  = Parcel.getFeatureSimularity(squarenessDeviation , Parcel.squarenessMaxDeviation            )
        colorSimularity       = Parcel.getFeatureSimularity(colorDeviation      , Parcel.colorMaxDeviation                 )

        #calculating the universal features confidence
        universalFeaturesConfidence = volumeSimularity**Parcel.volumeWeight * dimensions1Simularity**Parcel.dimension1Weight * dimensions2Simularity**Parcel.dimension2Weight * dimensions3Simularity**Parcel.dimension3Weight * squarenessSimularity**Parcel.squarenessWeight * colorSimularity**Parcel.colorWeight
        return universalFeaturesConfidence

    @staticmethod
    def compareParcels(parcel1, parcel2):
        universalConfidenceThreshold = 0.5 #SKAL TUNES

        #compare timestamps
        timestampResult = Parcel.compareParcelTimestamps(parcel1, parcel2)
        if (timestampResult == "no match"):
            print("no match due to timestamp")
            return "no match"
        elif (timestampResult == "unknown"):
            print("no info gained from timestamp")

        #compare barcodes
        barcodeResult = Parcel.compareParcelBarcodes(parcel1, parcel2)
        if (barcodeResult == "match"):
            print("match due to barcode match")
            return "match"
        elif (barcodeResult == "no match"):
            print("no match due to barcode missmatch")
            return "no match"
        elif (barcodeResult == "unknown"):
            print("no info gained from barcode")

        #compare universal features
        universalFeatureConfidence = Parcel.compareParcelUniversalFeatures(parcel1, parcel2)
        print("Universal feature confidence = ", universalFeatureConfidence)

        if (universalFeatureConfidence < universalConfidenceThreshold):
            print("universal confidence too low")
            return("no match")





        #compare labels and barcodes
        minNumberOfLabels = min(parcel1.numberOfLabels, parcel2.numberOfLabels)
        minNumberOfBarcodes = min(parcel1.numberOfBarcodes, parcel2.numberOfBarcodes)

        numberOfStickers = minNumberOfLabels + minNumberOfBarcodes
        remainingConfidence = 1.0 - universalFeatureConfidence
        if(numberOfStickers == 0):
            print("no stickers found to compare final confidence is ",universalFeatureConfidence)
            return universalFeatureConfidence
        else:
            remainingConfidencePerSticker = remainingConfidence / numberOfStickers

        bestLabelConfidences = Parcel.getBestOneToOneConfidences(
            parcel1.labels,
            parcel2.labels,
            Label.compareLabels
        )

        bestBarcodeConfidences = Parcel.getBestOneToOneConfidences(
            parcel1.barcodes,
            parcel2.barcodes,
            Barcode.compareBarcodes
        )

        bestStickerConfidences = bestLabelConfidences + bestBarcodeConfidences
        stickerConfidenceBonus = 0
        for confidence in bestStickerConfidences:
            stickerConfidenceBonus += confidence*remainingConfidencePerSticker

        finalConfidence = universalFeatureConfidence + stickerConfidenceBonus
        print("stickers contributed ", stickerConfidenceBonus, " and the final confidence is ",finalConfidence)
        return finalConfidence

