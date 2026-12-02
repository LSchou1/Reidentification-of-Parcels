# Reidentification of Parcels

Fælles repository til bachelorprojektet. Hver del af projektet ligger i sin egen
mappe, så teamet kan arbejde og tilføje moduler uafhængigt af hinanden.

| Modul | Indhold |
| --- | --- |
| [model_training](model_training/README.md) | YOLO OBB-træning, annotering, validering, test, detektion samt Python- og MATLAB-analyse. |

Start med [installations- og kørselsvejledningen](model_training/README.md).
Kør modulets kommandoer fra `model_training/`.

De tre modelvægte (pretrained, batch 16 og batch 24) følger med i
`model_training/models/`. Billeder, annoteringer og øvrige træningsresultater
forbliver private og deles separat efter behov.
Nye teammoduler placeres i hver sin mappe i roden; fælles README opdateres med et link.
