# Orientering på pakken

Kør fra projektets rod med JSON-filen fra detektionen:

    model_training/.venv/bin/python -m features.label_orientation tmp/label_placement/placements.json

Hver linje viser billede, pakkens detektionsnummer, objektets klasse og nummer samt vinklen i grader. Kun objekter knyttet til én pakke medtages.

I Python kan du kalde `relative_angle(parcel_points, object_points)` med de fire OBB-hjørner i pixels fra hver detektion, i rækkefølge rundt om boksen. Funktionen trækker pakkens langsidevinkel fra objektets og omregner forskellen til intervallet [−90°, 90°). 0° er parallelt, og −90° er vinkelret. Positiv vinkel er med uret i billedet. For næsten kvadratiske bokse er valget af langside usikkert.
