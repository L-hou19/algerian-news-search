# Evaluation relevance rules

The `relevant` labels in `judgments_fr.csv` and `judgments_ar.csv` are assistant judgments based on each row's title and 500-character preview, following the rules below. They are not independent human labels. Review the labels and open the linked article where the preview is ambiguous before treating these scores as final human-assessed results. The current pool covers `raw`, `norm`, `stop`, `stem`, and `full` in both languages, plus French `lemma`; details and results are recorded in `run_notes.md`.

## French

- `fr01` Sonatrach or Algerian natural gas production, supply, exports, or investment is a main subject.
- `fr02` Western Sahara, the Polisario, or MINURSO is a main subject.
- `fr03` The Algerian national football team, its squad, or its competitive and qualifying matches is a main subject; club-only coverage is excluded.
- `fr04` Air Algérie routes, services, or ticket prices are a main subject; other airlines are excluded.
- `fr05` Pension entitlements, pension changes, or pension services for retirees in France or Algeria are a main subject.
- `fr06` Cybersecurity, cyber incidents, or personal-data privacy and protection is a main subject; general digital-economy coverage is excluded.
- `fr07` Algeria's military deployment to Niger or the political debate about that deployment is a main subject.
- `fr08` Algerian cinema, arts, culture, or cultural festivals and events are a main subject.
- `fr09` Oil prices or changes in petroleum-product prices are a main subject; general energy trade and production are excluded.
- `fr10` The Kherrata tunnels or their traffic status is a main subject.

## Arabic

- `ar01` Algerian national-team coverage tied to CAF competitions, the Africa Cup, or its qualifiers is a main subject.
- `ar02` The Algerian army's activities, exercises, deployments, or official doctrine is a main subject.
- `ar03` Ahmed Attaf's bilateral diplomatic meetings or cooperation discussions are a main subject.
- `ar04` Drug trafficking, drug seizures, or drug enforcement is a main subject.
- `ar05` Algeria's prime minister meeting with the Iraqi president is a main subject.
- `ar06` Western Sahara, the Polisario, or the Sahrawi issue is a main subject.
- `ar07` Oil or petroleum-fuel prices are a main subject.
- `ar08` The Algerian national football team's matches, preparation, or squad is a main subject; club-only coverage is excluded.
- `ar09` Algerian school education, including ministry policy, curriculum, exams, or staffing, is a main subject.
- `ar10` A Qatar or Singapore ambassador's meeting with an Algerian official is a main subject.
