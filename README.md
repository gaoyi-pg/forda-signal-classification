# FordA signal classification

A reproducible experiment on the UCR FordA engine-noise benchmark. Given a sequence of 500 samples, the task is to identify the presence of an engine symptom. Compare four time-domain features, frequency-band features, a one-dimensional convolutional network, and a small Transformer.

## Quick start

Use Python 3.11 or 3.12 and an activated virtual environment. Install the CPU dependencies and place the two FordA tables in `data/` (create this directory first).

```sh
python -m pip install -r requirements.txt
```

Download the [training table](https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TRAIN.tsv) and [test table](https://raw.githubusercontent.com/hfawaz/cd-diagram/master/FordA/FordA_TEST.tsv) under those filenames. Decompressed whitespace-delimited `FordA_TRAIN.txt` and `FordA_TEST.txt` also work. Each row begins with its class, followed by 500 measurements. The label mapping is −1 → 0 and +1 → 1. See the [dataset description](https://www.timeseriesclassification.com/description.php?Dataset=FordA).

```sh
# Replay the two neural checkpoints on all 1,320 test signals.
python fcn.py --data-dir data

# Refit both feature baselines and the Transformer.
python compare_forda.py --data-dir data --output-dir runs/comparison-01

# Retrain the earlier FCN with validation-loss early stopping.
python fcn.py --data-dir data --train-to runs/fcn-01/best.pt
```

The comparison script writes the selected Transformer checkpoint and metrics in a fresh directory. The FCN training command accepts an unused checkpoint filename.

## Recorded results

| Model | Validation accuracy | Test correct | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Random forest, time features | 74.62% | 956 / 1,320 | 72.42% | 0.7242 |
| Random forest, time and FFT features | 95.56% | 1,260 / 1,320 | 95.45% | 0.9545 |
| Compact Transformer | 93.48% | 1,216 / 1,320 | 92.12% | 0.9212 |
| Three-block FCN | 98.20% | 1,280 / 1,320 | 96.97% | 0.9697 |

Adding frequency-band features to the same 200-tree forest improved official test accuracy by **23.03 percentage points**. Full confusion matrices and split details are in the [comparison results](results/metrics.json) and [earlier FCN evaluation](results/fcn.json).

## Development notes

- The first baseline keeps peak-to-peak amplitude, average absolute change, zero-crossing rate, and mean product of adjacent samples. The extension removes the mean, applies a Hann window, excludes DC, and aggregates relative FFT power into ten bands.
- The FCN applies three Conv1d/BatchNorm/ReLU blocks with 64 channels, global average pooling, and a two-class head. The checkpoint came from the original training exercise. The portable trainer uses a seeded loader and early stopping after ten stale epochs.
- The Transformer maps the waveform to 50 tokens, adds learned positions, and applies two four-head encoder layers. Epoch 11 of 18 had the best validation accuracy.
- All comparisons use the same seed-42 split of the official 3,601 training rows into 2,880 training and 721 validation examples. Evaluation uses the official test file. A random-forest baseline and FCN were explored before the Transformer extension, so this benchmark is an engineering comparison across iterations.

The reported scores apply to FordA's two labels and fixed test set. Deployment on a new sensor or vehicle would require separate recordings and validation.

## Attribution

The scripts and author-trained weights are available under the [MIT license](LICENSE). FordA is credited to the [UCR/UEA time-series archive](https://www.timeseriesclassification.com/description.php?Dataset=FordA). The download links point to the [time-series benchmark mirror](https://github.com/hfawaz/cd-diagram). Dataset files are obtained separately.
