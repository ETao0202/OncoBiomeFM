# OncoBiome-Bench: Zero-Leakage Pan-Cancer Microbiome Foundation Model Benchmark

OncoBiome-Bench establishes four strict zero-leakage evaluation tracks designed to prevent BioProject overlap, study-level memorization, and single-pipeline overfitting in fecal microbiome foundation models.

## Official Tracks & Baselines

### Track 1: Leave-Tumor-Family-Out Pan-Cancer Transfer (13 families, 40 study-assay groups)
| Model | Mean Group AUROC | Delta vs KrisEncoder |
| :--- | :---: | :---: |
| **KrisEncoder v6.1 (128d)** | **0.679** | — |
| RandomForest (genus) | 0.643 | -0.036 |
| 30M WGS Transformer | 0.617 | -0.062 |
| MGM (pretrained) | 0.601 | -0.078 |

### Track 2: Strict Matched WGS Head-to-Head (4 unseen families, 16 WGS groups)
| Model | Mean Group AUROC | 95% CI Delta |
| :--- | :---: | :---: |
| **KrisEncoder v6.1 (128d)** | **0.695** | — |
| TaxoMFM (retrained on matched WGS) | 0.590 | -0.105 (-0.140 to -0.069) |

### Track 3: Zero-CRC × Cross-Pipeline External Transfer (11 CMD3 MetaPhlAn CRC cohorts, n = 1,394, 0% CRC leakage)
| Model | Mean AUROC | Median AUROC | Sample-Weighted AUROC | Cohorts > 0.70 |
| :--- | :---: | :---: | :---: | :---: |
| **KrisEncoder Leave-Colorectal-Out (54 non-CRC projects)** | **0.6571** | **0.6422** | **0.6452** | **4 / 11** |

### Track 4: Cross-Assay Zero-Shot Transfer (16S → WGS)
| Model | Mean Group AUROC |
| :--- | :---: |
| **KrisEncoder (noalign + CLR)** | **0.6857** |
| **KrisEncoder v6.1 (`cross_v2`)** | **0.6752** |
| RandomForest (179 shared genera) | 0.6674 |
| KrisEncoder v6.0 (raw alignment) | 0.5962 |

### Boundary Control: Non-Cancer Leave-One-Study-Out Transfer (CMD3 IBD & T2D)
| Disease (5 studies each) | KrisEncoder 128d (`n=20` → `all`) | RF Species (`n=20` → `all`) | CLR Linear Species (`n=20` → `all`) |
| :--- | :---: | :---: | :---: |
| IBD (`n = 4,628`) | 0.6551 → 0.7167 | 0.6509 → 0.7735 | 0.7124 → 0.7706 |
| T2D (`n = 5,362`) | 0.4853 → 0.5143 | 0.4890 → 0.5748 | 0.5140 → 0.5738 |

## How to Benchmark Your Own Model
```bash
python3 oncobiome_bench/evaluate_benchmark.py \
  --predictions path/to/predictions.tsv \
  --track zero_crc_crosspipeline_cmd3 \
  --model-name YourModel
```
