# Week 3: Understanding the Mistakes

My Week 2 CNN got 99.09% on the MNIST test set. This week I wanted to see where it still goes wrong, and whether data augmentation could make it better.

## What's in this folder
- `confusion_matrix.png`: the confusion matrix for the test set
- `error_gallery.png`: 12 test images the model got wrong
- `augmentation_examples.png`: one digit and some random rotated/shifted versions of it
- `augmentation_comparison.png`: before vs. after augmentation
- `robustness_comparison.png`: both models on the normal test set and on a shifted/rotated one
- The notebook with all the code

## 1. Confusion matrix
Out of 10,000 test images, the model got 91 wrong. The most common mix-ups were:
- 4 predicted as 9 (7 times)
- 5 predicted as 3 (6 times)
- 7 predicted as 2 (5 times)
- 6 predicted as 4 (5 times)
- 3 predicted as 5 (5 times)

These are digits that look alike when someone writes them quickly or sloppily, so the mistakes make sense.

## 2. Error gallery
[Write 2-3 sentences about what YOU saw in your 12 images. For example: were some hard to read even for you? Were some very thick, slanted, or cut off? Did they match the mix-ups above?]

## 3. Data augmentation
For the second model I changed only one thing: the training images were randomly rotated (up to 10°) and shifted (up to 10%). The architecture, optimizer (Adam, lr 0.001) and 5 epochs stayed the same. The test images were not augmented.

| | No augmentation | With augmentation |
|---|---|---|
| Normal test accuracy | 99.09% (91 mistakes) | 98.92% (108 mistakes) |
| Final train accuracy | 99.31% | 97.94% |
| Shifted/rotated test accuracy | 72.94% | 95.86% |

For the last row I made a harder test set with stronger distortions (up to 15° and 15% shift) than I used in training. I generated it once, so both models were tested on exactly the same images.

## 4. What I learned
- A high accuracy number can hide weaknesses. My model scored 99.09% on the normal test set, but dropped to 72.94% when the digits were slightly shifted or rotated.
- On the normal test set, augmentation didn't help. It was slightly lower (98.92% vs 99.09%), but that's a small gap from a single run, so I can't say it really hurts. The MNIST test digits are already centered and upright, and the augmented model had a harder job during training (its train accuracy was lower).
- On the shifted/rotated digits, augmentation made a big difference: 72.94% to 95.86%. That matters for the drawing pad in Week 4, because people won't draw digits perfectly centered.
- Looking at the specific mistakes (confusion matrix and gallery) taught me more than the single accuracy number did.
- Limitations: I trained each model once, for only 5 epochs. Training longer or running it several times would give more reliable conclusions.
