# Label placement

En simpel feature efter object detection: placeringen af labels og barcodes relativt
til hver parcel. ML-modellen finder objekterne; denne kode beregner geometrien uden
ny træning. Både centrum og de fire hjørner gemmes i pakkens lokale koordinatsystem.

## Brug med den eksisterende model

Kør fra repositoryets rod med miljøet fra `model_training`:

```sh
model_training/.venv/bin/python -m features.label_placement --source /sti/til/billeder --output tmp/label_placement/placements.json
```

På Windows bruges `model_training\.venv\Scripts\python.exe` i stedet.
Miljøet installeres som beskrevet i `model_training/README.md`. Standardmodellen er
batch 16, confidence er 0.35 og device er CPU. De kan ændres med `--weights`,
`--confidence` og `--device`. En eksisterende outputfil overskrives ikke.

Hvis det generelle detection-system allerede har kørt YOLO, skal modellen ikke
køres igen. Send hvert Results-objekt direkte til:

```python
from features.label_placement import placements_from_yolo

features = placements_from_yolo(result)
```

Eller brug koordinater direkte:

```python
from features.label_placement import extract_placements, position_on_parcel

features = extract_placements([
    {'class': 'parcel', 'points': [[0, 0], [200, 0], [200, 100], [0, 100]]},
    {'class': 'label', 'points': [[40, 20], [60, 20], [60, 30], [40, 30]]},
])
# features['parcels'][0]['items'][0]['center_uv'] er [0.25, 0.25].
```

## Sådan læses resultatet

- `parcels`: hver detekteret pakke og dens tilknyttede `items` (labels/barcodes).
- `center_uv`: centrum relativt til pakken. `[0.5, 0.5]` er midten.
- `corners_uv`: objektets fire hjørner i samme koordinatsystem. Hjørner kan ligge
  uden for 0–1, hvis objektet rager ud over den detekterede pakke.
- `points`: de oprindelige pixelkoordinater; `confidence` bevares, hvis den findes.
- `unassigned`: objekter hvis centrum ligger uden for alle pakker eller inde i flere.
  Ved overlap angives kandidaterne i `candidate_parcel_indices`; vi gætter ikke.
- `detection_index`: indeks i billedets detection-liste, **ikke** et varigt pakke-ID.

`u` følger pakkens lange side mod højre i billedet (nedad hvis lodret). `v` står
vinkelret på `u`. Koordinaterne tager derfor højde for placering, skala og pakkens
OBB-vinkel, og afhænger ikke af hvilket hjørne YOLO returnerer først.

## Brug til genkendelse af samme pakke

Placeringen er en feature til senere sammenligning, ikke et færdigt re-identification
system. To pakker kan have samme label-layout, og en detection kan mangle.
En OBB fortæller heller ikke, hvilken ende af pakken der er den fysiske forende:
ved rotation kan `[u, v]` skifte til `[1-u, 1-v]`. Ved fremtidig sammenligning bør
begge retninger undersøges. Næsten kvadratiske pakker kan også få byttet akser
ved små målefejl. Perspektiv, overlap og synlige sider af en 3D-pakke er ikke løst
med denne simple 2D-feature.

Tilknytning bygger kun på objektets centrum. Fejlagtige bokse eller en skjult
pakke kan derfor stadig give en forkert tilknytning. Barcodes afkodes ikke.

Hvis du allerede ved, hvilken pakke et objekt hører til, giver
`position_on_parcel(parcel_points, object_points)` objektets centrum som `[u, v]`.
