## ADDED Requirements

### Requirement: The project MUST be delivered by 2026-12-10

The team SHALL maintain a dated implementation schedule with an internal freeze before 2026-12-10. Final data, model configurations, test results, report content, and submission artifacts MUST be frozen before packaging.

#### Scenario: Internal freeze is reached

- **WHEN** the internal freeze date arrives
- **THEN** no unreviewed experimental result may enter the final report or submission package

### Requirement: Work MUST be owned by six team members

The task plan SHALL assign each major workstream to one primary owner and provide explicit backup or review coverage for the others. Owners MUST record handoff artifacts so that work can continue if a member is unavailable.

#### Scenario: Task ownership is queried

- **WHEN** a project task is reviewed
- **THEN** its primary owner, required output, dependency, review owner, and deadline are identifiable

### Requirement: The final project MUST be reproducible

The submission SHALL include source code, dependency information, frozen data manifests, experiment configuration, result summaries, figure-generation steps, and a README with commands sufficient to regenerate accepted results.

#### Scenario: Reviewer reproduces a reported result

- **WHEN** a reviewer follows the README with the supplied environment and frozen manifests
- **THEN** the reviewer can identify and run the command associated with a reported experiment

### Requirement: Experiment analysis MUST be evidence based and chart supported

The report SHALL include training and validation curves, the required-model comparison, controlled tuning results, confusion matrix, per-class metrics, imbalance discussion, efficiency comparison, Grad-CAM, and representative error cases. Each figure MUST be connected to an explicit observation and conclusion.

#### Scenario: A result chart is included

- **WHEN** a chart appears in the report
- **THEN** the surrounding text explains what was compared, what changed, and what the result implies for the next experiment or final model

### Requirement: Submission naming and AIStudio publication MUST be verified

Before final submission, the submission owner SHALL compare file names, archive layout, report format, email subject, and AIStudio metadata against the teacher's latest instructions. The project owner SHALL verify that the AIStudio project is published and contains no identical task presentation already present on AIStudio.

#### Scenario: Naming template is unavailable

- **WHEN** the exact file or email naming template has not been confirmed
- **THEN** the submission remains unapproved and the blocker is assigned to the submission owner

#### Scenario: AIStudio project is ready

- **WHEN** the AIStudio project is published
- **THEN** its code, results, figures, and report link are accessible, and attribution for the CC BY 4.0 dataset and reused code is included

### Requirement: The final package MUST pass a full acceptance review

The team SHALL verify data-leakage checks, model independence, at least 15 complete experiments, result consistency, figure references, source attribution, and submission metadata before delivery.

#### Scenario: One acceptance check fails

- **WHEN** any required check reports failure
- **THEN** the package is returned to the responsible owner and cannot be marked ready for submission
