# Predicting refractive index from a crystal structure

Can a periodic crystal graph predict the electronic optical response of a material whose chemical system was absent during training? This study uses all 4,764 structures from the Matbench dielectric archive. The target is a **dimensionless refractive index** derived from Materials Project density-functional perturbation theory (DFPT). The two HfO₂ entries provide a small test of whether a model can distinguish structures with identical composition. [Matbench study](https://doi.org/10.1038/s41524-020-00406-3) · [Dielectric calculations](https://doi.org/10.1038/sdata.2016.134)

## Experiment

A chemical system is the unordered set of elements in a structure. For example, all Ba–O–Ti stoichiometries and polymorphs belong to the same partition. A deterministic hash of the element set assigns systems to training, validation, or test. The binary Hf–O system is reserved separately. Training can use other hafnium and oxygen compounds. This custom split addresses generalization to new element combinations. Official Matbench leaderboard scores use a different cross-validation protocol. [Matbench documentation](https://docs.materialsproject.org/services/ml-and-ai-applications/matbench)

| Partition | Crystals | Distinct chemical systems |
| --- | ---: | ---: |
| Training | 3,687 | 2,408 |
| Validation | 536 | 374 |
| Test | 539 | 386 |
| HfO₂ case study | 2 | 1 |

The graph connects every ordered atom pair within 4 Å, including neighbors in periodic images of the cell. Node inputs combine learned element embeddings with atomic number, mass, and covalent radius. Two message-passing layers use Gaussian distance features to aggregate neighboring atoms. The network pools by averaging over sites and predicts log refractive index. Training uses AdamW and a smooth L1 objective. The epoch with the lowest validation MAE supplies the saved weights. [Crystal graph background](https://doi.org/10.1103/PhysRevLett.120.145301)

The composition baseline uses 180 extremely randomized trees on element fractions and the mean, standard deviation, minimum, and maximum of each elemental descriptor. The constant baseline uses the training-set median. All three use the same training rows. Metrics are computed in the original index units.

## Measured results

| Model | Test MAE | Test RMSE | HfO₂ MAE (2 crystals) |
| --- | ---: | ---: | ---: |
| Periodic graph network | 0.368 | 1.750 | 0.157 |
| Composition trees | 0.464 | 1.761 | 0.041 |
| Training median | 0.723 | 1.939 | 0.168 |

The graph model reduced average absolute error by 20.7% relative to the composition trees on the 539 test crystals. Resampling entire test chemical systems 2,000 times gave a 95% percentile interval of **0.053 to 0.144** for the absolute MAE reduction. The interval is conditional on this split and training seed.

The largest graph error occurred on the Na₃As structure in archive row 4470. Its DFPT label was 31.00, while the graph predicted 2.69 and the trees predicted 3.08. This upper-tail error explains part of the gap between MAE and RMSE. In the separate hafnia pair, the graph ranked the structures in the observed order but overpredicted both indices. The composition model gave the same prediction to both and had lower absolute error.

| HfO₂ archive row | DFPT index | Graph prediction | Composition prediction |
| --- | ---: | ---: | ---: |
| 1267 | 2.193 | 2.343 | 2.257 |
| 1417 | 2.239 | 2.403 | 2.257 |

![Predicted versus DFPT refractive index and cumulative absolute error on the chemistry-disjoint test split](results/heldout.png)

The network had 16,481 trainable parameters. Validation selected epoch 14 of 20. In the recorded two-thread Apple Silicon CPU run, graph preparation took 10.6 seconds and graph-network fitting plus validation took 8.7 seconds. The training program recorded 21.0 seconds from entry to final metrics, excluding dependency installation and imports. Timings are single observations.

## Does neighborhood information help?

A follow-up control trained the same network on the same elements with empty edge lists. Every atom in that control receives zero neighbor messages. Element embeddings, atom-wise update layers, mean pooling, loss, optimizer, and maximum training epochs were shared. Within each seed, both models started with identical parameters and saw the same minibatch order. Each selected its own best epoch using validation MAE.

| Training seed | Graph MAE | Edgeless MAE | MAE reduction | 95% interval for reduction |
| ---: | ---: | ---: | ---: | ---: |
| 11 | 0.365 | 0.391 | 0.026 | 0.007 to 0.045 |
| 41 | 0.368 | 0.388 | 0.020 | 0.003 to 0.037 |
| 83 | 0.357 | 0.392 | 0.035 | 0.018 to 0.052 |
| 127 | 0.362 | 0.398 | 0.035 | 0.015 to 0.055 |
| 173 | 0.353 | 0.392 | 0.039 | 0.025 to 0.054 |

Across five seeds, using periodic neighborhoods reduced average test MAE from **0.392 to 0.361**, a 7.9% improvement. The paired reduction averaged 0.0311 with a sample standard deviation of 0.0078 across seeds. A paired bootstrap over the 386 test chemical systems gave a 95% interval of 0.0180 to 0.0430 for the seed-average reduction. Each bootstrap draw resamples whole chemical systems and retains their constituent crystals. These intervals describe variation over test chemistry on this split. The experiment measures the combined value of identifying neighbors and encoding their distances.

Run `python ablation.py` to repeat all ten fits, or `python ablation.py --verify` to check the stored predictions. Every test prediction from the original seed-41 graph run was reproduced. [Ablation metrics](ablation_results/metrics.json) · [Paired per-crystal predictions](ablation_results/test_predictions.csv)

## Reproduce the experiment

The commands below run from this directory. The original run used the CPU and Python 3.13. The first run downloads the 3.4 MB archive and verifies its SHA-256 against the Matminer metadata. GPU acceleration and Materials Project credentials are unnecessary. [Archive metadata](https://github.com/hackingmaterials/matminer/blob/main/src/matminer/datasets/dataset_metadata.json)

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python train.py
python verify.py
python plot.py
python predict.py --row 1267
```

`predict.py --structure path/to/structure.json` accepts an ordered, fully occupied periodic structure serialized with pymatgen's `Structure.as_dict()`. The output is a model estimate. Applying it to amorphous films, vacancy concentrations, resistance states or switching thresholds would require appropriate structures, targets and validation.

[Split manifest](results/split.csv) · [Per-crystal predictions](results/predictions.csv) · [Training history](results/learning_curve.csv) · [Machine-readable metrics](results/metrics.json) · [Checkpoint](results/model.pt)
