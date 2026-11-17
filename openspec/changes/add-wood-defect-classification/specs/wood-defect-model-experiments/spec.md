## ADDED Requirements

### Requirement: VGG11-BN and ResNet18 MUST independently perform the same eight-class task

The system SHALL train VGG11-BN and ResNet18 as two independent classifiers. Each model MUST consume the same 224×224 defect crop, produce an eight-class prediction by itself, and be able to run without the other model.

The models MUST NOT be arranged so that one model performs localization, feature extraction, or another role for the other model.

#### Scenario: Independent VGG11-BN evaluation

- **WHEN** the frozen VGG11-BN model receives a test crop
- **THEN** it outputs one of the eight wood-defect classes without invoking ResNet18

#### Scenario: Independent ResNet18 evaluation

- **WHEN** the frozen ResNet18 model receives the same test crop
- **THEN** it outputs one of the eight wood-defect classes without invoking VGG11-BN

### Requirement: Required model comparisons MUST use identical data and initialization policy

Both required models MUST use the exact accepted train, validation, and test manifests. Their initialization policy MUST be the same: both use ImageNet initialization only if explicitly permitted, otherwise both train from random initialization.

#### Scenario: Fair model comparison

- **WHEN** VGG11-BN and ResNet18 final results are compared
- **THEN** both use the same frozen split, image size, label mapping, and initialization policy

#### Scenario: Pretraining policy is asymmetric

- **WHEN** one required model uses pretrained weights and the other does not
- **THEN** the run is rejected as a final model comparison

### Requirement: At least fifteen controlled experiments MUST be recorded

The project SHALL record at least 15 distinct training attempts covering the required models and at least four of the following factors: learning rate, optimizer, depth, width, activation function, augmentation, label smoothing, and class-imbalance strategy.

Each experiment MUST record model name, initialization, split version, input size, optimizer, learning rate, batch size, epoch budget, augmentation, imbalance strategy, seed, stopping epoch, validation accuracy, validation Macro-F1, test metrics when applicable, training duration, and checkpoint path.

#### Scenario: Experiment count is audited

- **WHEN** the experiment ledger is evaluated
- **THEN** it contains at least 15 unique, reproducible configurations with no duplicated configuration counted as separate attempts

#### Scenario: Incomplete experiment is encountered

- **WHEN** an experiment lacks its configuration or result record
- **THEN** it is marked incomplete and cannot be used as evidence for the tuning score

### Requirement: Test data MUST remain unseen until a configuration is frozen

Model selection SHALL use only training and validation data. The test split MUST be evaluated only after a model and configuration are frozen, and the final evaluation MUST preserve the frozen label mapping and manifest.

#### Scenario: Configuration is selected

- **WHEN** a candidate model has completed hyperparameter selection
- **THEN** the validation result is used to freeze the configuration before the test evaluation is launched

#### Scenario: Final test is repeated

- **WHEN** a frozen model is evaluated more than once
- **THEN** every evaluation is logged and the report identifies which result is the declared final result

### Requirement: Evaluation MUST expose accuracy, class imbalance, and efficiency

The final evaluation SHALL report Top-1 Accuracy, Macro-F1, per-class Precision, Recall, F1, a confusion matrix, parameter count, model size, average inference time, and peak GPU memory for each required model.

#### Scenario: Majority-class prediction inflates accuracy

- **WHEN** a model has high Top-1 Accuracy but weak Macro-F1 or weak minority-class recall
- **THEN** the report identifies the imbalance and discusses the affected defect classes

### Requirement: Finalists MUST be revalidated across seeds

The selected configuration for each required model SHALL be retrained with at least three documented random seeds, unless the deadline review explicitly records a justified deviation.

#### Scenario: Seed stability is reported

- **WHEN** repeated finalist runs are complete
- **THEN** the report provides mean and standard deviation for the primary classification metrics
