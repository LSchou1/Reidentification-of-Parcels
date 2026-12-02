# Træn original YOLOv8s-OBB — 50 epoker, batch 32

Pakken indeholder originale `yolov8s-obb.pt`, det faste datasæt og et selvstændigt træningsscript. Klasser: barcode, label, parcel. Samme opdeling som de tidligere forsøg: 175 træningsbilleder, 75 valideringsbilleder og 76 testbilleder. Testbillederne bruges ikke til at vælge den bedste epoke.

## 1. Klargør computeren

Pak ZIP-filen helt ud på en lokal disk, og åbn en terminal i mappen med denne guide. Brug Python 3.12 og en GPU med tilstrækkelig hukommelse. Batch 32 ved 1280 pixels kunne ikke gennemføres på afsenderens M4 Pro med 48 GiB delt RAM. Det præcise CUDA-hukommelsesbehov er ikke målt. Kontroller ledig plads til pakken, Python-miljøet og resultaterne.

Opret et nyt miljø:

```text
python -m venv .venv
```

Aktivér det på Windows PowerShell med `.venv\Scripts\Activate.ps1`, på Windows cmd med `.venv\Scripts\activate.bat`, eller på Linux med `source .venv/bin/activate`. På nogle Linux-systemer hedder Python-kommandoen `python3` før aktivering.

Installér først **torch og torchvision med CUDA-understøttelse** efter vejledningen på https://pytorch.org/get-started/locally/ — vælg det rigtige operativsystem og en CUDA-version, som driveren understøtter. Installér derefter:

```text
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('Torch:', torch.__version__)"
```

CUDA skal vise `True`, hvis træningen skal bruge NVIDIA-GPU. Scriptet stopper med en besked, hvis CUDA mangler.

## 2. Kontrollér pakken og start

```text
python train.py --check-data
python train.py --device 0
```

`0` er første NVIDIA-GPU. Scriptet håndterer selv filstier, også på Windows. Redigér ikke datasættet eller genopdel billederne. Træningen starter fra de originale vægte og bruger **50 epoker, batch 32, imgsz 1280 og seed 0**. `patience: 0` slår early stopping fra, så alle 50 epoker gennemføres. Seed 42 i afsenderens oprindelige konfiguration gælder datasætopdelingen; de tidligere træningskørsler brugte seed 0.

Hvis GPU'en løber tør for hukommelse, gem fejlbeskeden og GPU-modellen. Sænk ikke batch eller billedstørrelse for dette forsøg, da det vil ændre sammenligningen. Pakken bruger Ultralytics 8.4.115. Afsenderens Mac-kørsler brugte Torch 2.15.0; CUDA-installationen kan have en anden Torch-version. Resultater kan variere mellem GPU-platforme, selv med samme seed.

## 3. Send resultater tilbage

Efter træningen viser scriptet bedste validerings-mAP50–95 og epoken. Pak hele `results/original_e50_b32/` som ZIP og send den tilbage. Den indeholder blandt andet:

- `summary.json`: bedste mAP50–95, epoke, indstillinger og programversioner.
- `results.csv`: målinger for hver epoke.
- `args.yaml`: de faktiske træningsindstillinger.
- `weights/best.pt` og `weights/last.pt`: trænede vægte.

Tidligere reference: batch 16, 50 epoker, imgsz 1280 gav bedste validerings-mAP50–95 **0,69397 (69,397 %)** ved epoke 40. Den bedste model udvælges af Ultralytics' fitness-kriterium; `summary.json` finder eksplicit den højeste mAP50–95 i CSV-filen.

For at gentage træningen skal den tidligere resultatmappe flyttes først; scriptet overskriver den ikke. `checksums.json` kontrollerer indholdet af den leverede pakke. `dataset/manifest.json` gælder pakkens portable datasæt; `provenance/` gemmer afsenderens oprindelige konfiguration og manifest som reference.

Dokumentation: https://docs.ultralytics.com/modes/train/
