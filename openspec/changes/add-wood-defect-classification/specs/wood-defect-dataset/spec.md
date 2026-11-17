## ADDED Requirements

### Requirement: YOLO annotations MUST be converted into traceable classification samples

The data preparation pipeline SHALL parse `data.yaml` and all YOLO annotation files, map each valid bounding box to one of the eight configured defect classes, and create one classification crop per valid annotation.

Each output crop MUST be traceable through a manifest containing at least the crop path, source group, source image, box index, class ID, class name, split, and original box coordinates.

#### Scenario: Complete annotation is converted

- **WHEN** a YOLO annotation has a valid class ID and positive normalized width and height
- **THEN** the pipeline creates a classification crop and records its source and split in the manifest

#### Scenario: Invalid annotation is excluded

- **WHEN** an annotation has zero or negative width or height, malformed fields, or coordinates outside the supported range
- **THEN** the pipeline excludes the box, records the reason in `excluded_boxes.csv`, and does not silently discard it

### Requirement: Data splits MUST prevent source-group leakage

The pipeline SHALL derive a source group from the first four filename characters and MUST assign every image in a source group to exactly one of training, validation, or test.

The final split MUST have no source-group intersection across training, validation, and test. The original Roboflow split MAY be retained only as a leakage-analysis baseline and MUST NOT be used for final model selection or final reported accuracy.

#### Scenario: Source group is assigned once

- **WHEN** multiple images share the same first-four-character source group
- **THEN** all those images and all crops generated from them appear in the same split

#### Scenario: Cross-split leakage is detected

- **WHEN** any source group appears in more than one split
- **THEN** dataset validation fails before model training starts

### Requirement: Classification crops MUST preserve defect context

The pipeline SHALL center each crop on a defect box, add approximately 20% context around the box, preserve the defect aspect ratio by padding to a square, enforce a minimum crop side of 64 pixels when the source image permits it, and resize the result to 224×224.

#### Scenario: Small defect is cropped with context

- **WHEN** an annotated defect is smaller than the requested crop size
- **THEN** the pipeline creates a centered square crop with additional board context and resizes it to 224×224

#### Scenario: Defect is near an image edge

- **WHEN** the expanded crop would cross the source image boundary
- **THEN** the pipeline shifts or pads the crop deterministically, keeps valid coordinates, and records the resulting crop geometry

### Requirement: Dataset statistics and exclusions MUST be reproducible

The pipeline SHALL emit class counts by split, source-group assignment, excluded-box reasons, processing configuration, and a frozen manifest using a documented deterministic seed.

#### Scenario: Dataset is regenerated

- **WHEN** the same original dataset and processing configuration are used
- **THEN** the pipeline recreates the same source-group split and equivalent manifest without relying on the mutable original Roboflow split

#### Scenario: Class coverage is insufficient

- **WHEN** a training split lacks a class or the validation or test split cannot cover all required classes under the chosen grouping
- **THEN** the pipeline reports the missing coverage and prevents the dataset from being marked accepted

### Requirement: Training, validation, and test distributions MUST remain auditable

The accepted dataset SHALL provide separate class distributions for all three splits, and any resampling or class weighting MUST be applied only during training on the training split.

#### Scenario: Training uses imbalance handling

- **WHEN** the training configuration enables class weights or weighted sampling
- **THEN** the validation and test manifests and image files remain unchanged from their natural distributions
