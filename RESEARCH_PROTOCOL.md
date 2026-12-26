# Research protocol

How evidence is collected, labelled and accepted in this project. The researcher
decides on assumptions, interpretation, direction and conclusions.

## Scope

The project studies electron/proton separation with the AMS-02 ECAL in simulation.
The current priority is a reference classifier built from published AMS shower
variables, and the question of which further variables add information to it
([`docs/REFERENCE_CLASSIFIER.md`](docs/REFERENCE_CLASSIFIER.md)).

Methods are justified in this order: AMS practice, then other calorimeters, then
theory. A good statistical score is not evidence of correct physics.

## Evidence labels

Every result in the research log carries one label.

| Label | Meaning |
|---|---|
| ESTABLISHED | Checked against a primary source, or passed a test registered before it was run |
| DEVELOPMENT | Measured on development data; not a final claim |
| EXPLORATORY | Not registered, or without enough events; no claim follows |
| NEGATIVE | A registered test that gave no usable result |
| CLOSED | Tried under a rule stated in advance and not adopted |
| GAP | A literature fact or number that has not been verified |

Facts, model assumptions, hypotheses, interpretations and open questions are kept
apart, and a statement never moves between them silently. Negative, inconclusive
and withdrawn results stay in the record.

## Sources

1. AMS documentation and peer-reviewed AMS publications decide detector facts.
2. For physics and mathematics: primary literature, then textbooks and reviews.
3. General calorimeter values never replace AMS values without a note.
4. A claim that affects the implementation is read in the source and cited with
   page, section, equation or figure.

Each such assumption is marked as AMS-specific evidence, established in the relevant
regime, transferred approximation, project assumption, or unresolved.

When a question decides a model or a conclusion, the literature is searched with a
neutral question first, including contradicting evidence and null results. Only then
is it compared with the code. A mismatch is a finding, not something to explain away.

## Before a new method

State its purpose, assumptions, mathematical definition, units and range, expected
limiting behaviour, validation plan and sources.

## Experiments

Recorded before the run:

- question, hypothesis and alternative, and what each predicts;
- variables, controls and confounders, in particular energy and incidence angle;
- samples, metrics, statistical analysis and sanity checks;
- every threshold, with the reason for its value;
- random seeds, configuration, commit and the command to repeat it.

Registered tests are identified by a hash of their text. Rules are not relaxed after
a result is seen. A later change is a dated amendment.

**Sealed samples** may be opened once, for a stated purpose and with a registered
analysis ([`research/sealed/README.md`](research/sealed/README.md)). Events with
`event_index % 4 == 3` are not used for fitting the fast simulation.

## Checks before a result is accepted

- Units, coordinate conventions, geometry, energy and angular range.
- Validity range of every parametrisation, and known differences between simulation
  and data.
- The definition of each variable matches the source it is compared with. If not, the
  result is about the definition, not the physics.
- The x and y views of the ECAL are not mixed.
- Finite resolution is quantified before a dimension or scaling exponent is
  interpreted. Branching or irregular showers are not evidence of fractals or chaos.

## Comparing classifiers

- Compared models receive the same events and information, and similar tuning effort.
- Strong conventional baselines are always included.
- Test events are not used for tuning. AUC is a diagnostic, not a target.
- Rejection is quoted with exact limits. Zero passing protons gives a lower limit, not
  a measurement.
- Variation over seeds and training events is reported.
- The same rules apply to any future quantum model. No advantage is assumed.

## Code and notebooks

Reusable methods live in `src/ams_ecal/` with tests in `tests/`. Notebooks explain a
finished model and call tested code. They do not hold the only version of a method.

## Use of AI tools

AI agents search, implement, test and review under the researcher's direction. Their
output becomes a conclusion only when the researcher accepts it. A review means
independent reconstruction, not agreement. Rules for agents are in
[`CLAUDE.md`](CLAUDE.md).
