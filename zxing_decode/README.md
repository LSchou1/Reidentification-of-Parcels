# Barcode-test med Zivid API og YOLO + ZXing

Brug det frosne test-split med 76 billeder og 245 annoterede barcodes. Testen læser
de gemte YOLOv8s-OBB batch 16-forudsigelser ved confidence 0,30. Før afkodningen
kontrollerer scriptet, at de genskaber 231 true positives, 21 false positives og
14 false negatives ved polygon-IoU 0,50. Detektionsscoren bruger de oprindelige
hjørner for både modelbokse og annoteringer. Zivid API leverer selv akseparallelle
bokse, som også bruges direkte i polygon-IoU.

## Kør på Windows

1. Udpak overleveringspakken, og åbn PowerShell i den udpakkede mappe med
   `data`, `model_training` og `zxing_decode`. Pakken indeholder de 76 frosne
   PNG-filer, deres annoteringer, de gemte modelprediktioner og checkpointet
   til kontrol af modelversionen. Testen bruger de gemte YOLO-fund, så der
   skal hverken installeres PyTorch eller køres inference igen.
2. Brug 64-bit Python 3.12. Installer Zivid SDK 2.19.0 til Windows x64, og
   placer teamets barcode-licens i `%LOCALAPPDATA%\Zivid\API\License.yml`.
   Scriptet åbner optagelserne direkte. Zivid Studio kan være lukket.
   [Zivid SDK](https://www.zivid.com/software-downloads) · [Licensvejledning](https://support.zivid.com/en/latest/camera/api-reference/zivid-software-licensing.html)

   ```powershell
   py -3.12 -m venv .\data\environments\zxing
   $python = '.\data\environments\zxing\Scripts\python.exe'
   & $python -m pip install -r .\zxing_decode\requirements.txt zivid==2.19.0
   & $python -c "import zivid, zxingcpp, cv2; print('Python imports OK')"
   ```

3. Åbn `test_pairs.csv`. Den har én række for hvert af de 76 testbilleder.
   Find ZDF-filerne i teamets oprindelige optagelser. `original_zdf` angiver
   det forventede filnavn ud fra den oprindelige PNG, og `original_png` er
   kildestien fra `split.json`. `test_png` er navnet på den tilsvarende PNG i pakkens
   `data/output/obb/final/dataset/images/test/`. Behold PNG-filerne i den
   mappe. Angiv i `$zdfRoot` stien til teamets originale ZDF-filer. Scriptet
   søger også i undermapper. Der skal være én fil med hvert angivet navn.

   ```powershell
   $zdfRoot = 'D:\Sti\Til\OriginaleZdf'
   & $python -m zxing_decode.evaluate --mode check-files --zdf-root $zdfRoot
   ```

   Filkontrollen bekræfter checksums for de frosne PNG-filer og deres
   annoteringer og lister alle manglende ZDF-filnavne. Hvis du kun har ét par
   klar, kan du fortsætte med piloten for det par. Hvis en optagelse kun blev
   gemt som PNG, mangler den 2D-frame i Zivid-format, som API'et kræver.

4. Kør piloten fra en række i CSV'en. Kommandoen bruger første række som
   eksempel. Vælg et andet `test_png`, hvis du har en anden ZDF klar.
   Piloten åbner 2D-framen fra ZDF-filen og kontrollerer, at dens pixels
   er identiske med pakkens PNG. Kør hele testen, når alle 76 par er klar.

   ```powershell
   $pair = Import-Csv .\test_pairs.csv | Select-Object -First 1
   & $python -m zxing_decode.evaluate --zdf-root $zdfRoot --pilot $pair.test_png --output data/reports/zxing_decode/pilot
   & $python -m zxing_decode.evaluate --zdf-root $zdfRoot --output data/reports/zxing_decode/comparison
   ```

   `summary.csv`, `details.json` og billederne i `images/` ligger i den valgte
   outputmappe. Sammenligningsbillederne viser YOLO + ZXing og Zivid API side om
   side med nummererede barcode-bokse. Med `--mode yolo-zxing` vises kun YOLO +
   ZXing. Grøn betyder afkodet, rød ikke afkodet og orange tvetydig; nummerlisten
   under billedet viser status, format og afkodet værdi.
   Lange værdier kan være forkortet i billedet og findes fuldt ud i `details.json`.
   Billederne indeholder optagelser og barcode-værdier og skal beholdes lokalt.
   Vælg en ny mappe under `data/reports/zxing_decode/` for hver kørsel;
   eksisterende outputmapper overskrives ikke. Dette Python 3.12-miljø er adskilt
   fra Zivid-pipelineens Python 3.13-miljø.

## Sammenlign ZXing-forbehandling

Brug de samme PNG-filer og gemte YOLO-bokse til at sammenligne afkodning uden
nye optagelser. Tilføj `--compare-preprocessing` til sammenligningen med Zivid
API, eller kør kun ZXing uden ZDF-filer:

```powershell
& $python -m zxing_decode.evaluate --mode yolo-zxing --compare-preprocessing --output data\reports\zxing_decode\preprocessing
```

`yolo_zxing` er den uændrede baseline. `padded` prøver en 40 % større crop
uden maske. `deskew` retter boksen op, prøver 40 % og 75 % større crops
og skalerer gråtone- og grønkanalen 3×. `sharpen` prøver de samme varianter
med skarpere kontrast langs kanterne. `combined` samler de tre varianter uden
baseline, tæller en læsning én gang pr. boks og markerer modstridende læsninger
som tvetydige. Kun læsninger med centrum i den oprindelige YOLO-boks accepteres.

Sammenlign `decoded_matched` og `decoded_unmatched` i `summary.csv` på rækkerne
med `scenario=all` og `kind=all`. Summen viser antallet af afkodede bokse,
ikke om teksten er korrekt. Billederne viser `combined`, mens resultaterne
for alle varianter gemmes i `details.json`.

## Facit for afkodede værdier

Kommandoen `python -m zxing_decode.evaluate --mode prepare --output data/reports/zxing_decode/facit`
genererer `test_pairs.csv` og `references.json`. Udfyld `kind` med `"1d"` eller
`"2d"`, når typen kendes. Skriv en uafhængigt verificeret `text` som en streng,
f.eks. `"00123456"`. Brug det trykte nummer eller en separat scanning som
facit. Behold `null` for ukendte værdier, og lad hjørner og rækkefølge stå.
Tilføj `--references data/reports/zxing_decode/facit/references.json` til testkommandoen
for at beregne korrektheden af de aflæste værdier. Uden facit viser testen
detektionsscore og antal afkodninger.

Ved brug direkte fra repoet er standardstierne
`data/output/obb/final/dataset/` og `data/output/obb/final/batch16/test/analysis.json`.
Brug `--dataset` og `--ml-report` til andre placeringer. Checkpointet læses
fra `model_training/models/batch16-best.pt`. Kør `--mode prepare` for at
generere fillisten til en lokal kørsel.

## Læs resultatet

`summary.csv` indeholder de samlede tal og opdelingen på `Single_label_up`,
`Single_label_down` og `Overlap`. Rækken `yolo_zxing` viser YOLO's
detektionsscore og ZXing's afkodning af de samme bokse med billedets oprindelige
pixels og orientering. ZXing-masken er 15 % større end boksen i begge retninger.
Centrum af en afkodning skal ligge inden for selve YOLO-boksen. For begge
metoder matches boksene én til én ved polygon-IoU mindst 0,50. Et ekstra fund
forbliver en false positive, også når det giver en afkodet værdi.

- **Detektion:** Brug precision, recall og F1 fra rækker med `kind=all`.
  Rækker opdelt på 1D og 2D viser recall efter annoteret type. Ekstra fund kan
  ikke fordeles ud fra en reference, så precision og F1 er tomme i typerækkerne.
  For Zivid omfatter 1D også kandidater uden tekst. SDK'ets 2D-kald returnerer
  kun fund, hvor det samlede detektions- og afkodningstrin lykkes.
- **Afkodning:** Brug både andelen korrekt blandt fundne barcodes med kendt
  facit og andelen korrekt blandt alle barcodes med kendt facit. Den sidste
  medregner oversete barcodes. Kolonnerne `known` og `references` viser, hvor
  stor en del af datasættet der har facit. Tomme andele angiver en tom nævner.

`details.json` indeholder boksene, prædiktionsmatch og aflæste værdier pr.
forekomst. Behold denne fil og facitfilen lokalt under `data/reports/`. Brug de aggregerede
tal fra `summary.csv` i rapporten.
