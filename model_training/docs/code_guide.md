# Sådan læser du koden

Start med `obb.py`, hvis du er ny i projektet. Den vælger, hvad programmet skal
udføre. Du behøver ikke forstå billedbehandling eller modellens matematik for at
følge denne del. Koden bruger engelske navne, så de passer til Python og YOLO.

## Filerne og deres ansvar

| Fil | Hvad skal du lede efter? |
| --- | --- |
| `obb.yaml` | Indstillinger: model, datasæt, epochs, batch og confidence. |
| `obb.py` | Brugerens kommando, kontrol af input og rækkefølgen af trinene. |
| `src/obb_workflow.py` | Kontrol af annoteringer, datasplit og kald til YOLO. |
| `src/obb_evaluation.py` | Matching af bokse, precision, recall, F1 og rapporter. |
| `src/obb_analysis.py` | Kurver og valg af bedste epoch fra `results.csv`. |
| `src/obb_gallery.py` | Generering af siden til annotationseditoren. |
| `tests/` | Små eksempler på forventet adfærd og fejl, der skal afvises. |

## Følg én træning fra start til slut

Ved `python obb.py train` sker følgende:

1. `parse_arguments()` læser kommandoen og eventuelle indstillinger som `--config`.
2. `main()` læser YAML-filen og finder mapper og modeller.
3. `run_stage("train", ...)` starter `src.obb_workflow` med samme Python-miljø.
4. Workflowet kontrollerer det fastlåste datasæt og kalder YOLOs `model.train()`.
5. Den nye models `best.pt` bruges til validation. Her vælges confidence ud fra F1.
6. Test bruger den gemte confidence og IoU fra validation. Testdata bruges ikke til
   at vælge disse thresholds.

Datasplittet oprettes separat med `python obb.py split` før træningen.
`run_stage()` sender arbejdet til en ny Python-proces; det er derfor, den bygger en
liste med kommandolinjeargumenter i stedet for at kalde træningsfunktionen direkte.

## De vigtigste begreber i koden

- **`Path`** repræsenterer en filsti. `folder / "file.json"` samler en sti;
  skråstregen er her ikke division.
- **`config`** er en dictionary med indstillingerne fra YAML, eksempelvis
  `config["training"]["epochs"]`.
- **`samples`** er billedoplysninger og tilhørende annoteringer. Et sample har blandt
  andet navn, filsti og labels.
- **`references`** er de manuelt annoterede bokse. **`predictions`** er modellens bokse.
- **OBB** betyder oriented bounding box. Boksen beskrives ved fire hjørner:
  `[x1, y1, x2, y2, x3, y3, x4, y4]`.
- **Normaliserede koordinater** er mellem 0 og 1. Ved eksport divideres x med
  billedets bredde og y med højden. Ved evaluering omregnes de til pixels igen.
- **Et hash** er et fingeraftryk af filens indhold. `manifest.json` indeholder
  datasættets filhashes, så programmet kan opdage ændringer efter splittet.

## Sådan tælles detektioner

Læs `match()` og derefter `scores()` i `src/obb_evaluation.py`.
`match()` tager først prediction med højest confidence og finder den ledige
annotation med størst IoU. En annotation kan kun matches én gang. Normalt skal
klasserne også være ens; til confusion matrix kan klasserne være forskellige.

- **TP (true positives):** korrekt matchede predictions.
- **FP (false positives):** predictions uden et match.
- **FN (false negatives):** annoteringer uden et match.

Eksempel: 8 matches, 2 ekstra predictions og 4 oversete annoteringer giver
precision `8 / (8 + 2) = 0,80` og recall `8 / (8 + 4) ≈ 0,67`.
F1 kombinerer de to mål. `scores()` returnerer både tællinger og scores.

## Små ændringer og kontrol

Ændr træningsindstillinger i YAML. Hvis du ændrer Python-koden, kør fra
`model_training/` med projektets Python-miljø:

```sh
python -m pytest -q
```

Brug et nyt `run_name` til en ny træning. Et eksisterende datasplit eller en gammel
resultatmappe skal ikke overskrives for at afprøve en kodeændring. Små syntetiske
testdata kan kontrollere koden; de siger ikke noget om modellens kvalitet på rigtige
pakker.
