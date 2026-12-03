# Gennemsnitsfarve i Lab8

Fra projektets rod kan du måle en Zivid-optagelse med miljøet fra `zivid_detection`:

    python -m features.avg_color capture.zdf --empty-conveyor empty-belt.zdf

Kommandoen bruger Zivids standarddetektorer. Den finder pakkekonturen i højdekortet, omsætter konturens koordinater til det oprindelige 2D-billede og bruger label- og barcodehjørnerne fra samme frame. Brug samme kameraposition til begge optagelser. På et bånd i bevægelse kan tidsforskellen mellem 2D og 3D give forskydning i masken.

Du kan også køre `python -m features.avg_color contours.json` med et eksisterende resultat beriget med `contour_px` på hver pakke. Konturen er en liste af `[x, y]`-punkter i samme billedkoordinater som label- og barcodehjørnerne. Filen bruger samme `images`, `parcels`, `items` og `unassigned` struktur som `label_placement`. Den almindelige `label_placement`-fil uden konturer skal beriges først. For ét område kan du kalde `average_lab(image, boundary, excluded)` med BGR-billedet, konturen og en liste af label- eller barcodehjørner, der skal trækkes fra. For en hel Zivid-frame kan du kalde `average_from_zivid(analysis)` på en eksisterende `FrameAnalysis`, f.eks. fra en kørsel med YOLO som labeldetektor.

- **Pakke:** Pixels inden for pakkekonturen, minus overlap med labels og barcodes.
- **Label:** Pixels inden for labelområdet, minus overlap med barcodes. Zivids barcode-only-område behandles som en barcode og giver ingen selvstændig labelfarve.

Hver pixel konverteres først fra BGR til OpenCVs 8-bit Lab, som i `getParcelColor`. Lab-kanalerne har intervallet 0–255. Neutral `a` og `b` er 128. Resultatet er det aritmetiske gennemsnit per kanal, med decimaler. `box_pixels` er antallet af pixels inden for måleområdet før fradrag, og `used_pixels` er antallet brugt. En tom maske giver `mean_lab: null`.

Zivid-kataloget beregner sin egen medianfarve med samme kodning. Denne feature giver et separat gennemsnit fra 2D-billedet.
