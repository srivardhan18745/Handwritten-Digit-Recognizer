# Week 4: Handwritten Digit Recognizer (live demo)

Draw a digit (0-9) on the sketchpad and the app shows the top-3 predictions with confidence.

**Live demo:** https://handwritten-digit-recognizer-6tas.onrender.com

**Demo video:** https://drive.google.com/file/d/1yCGLe6m6m87DHSnd7AbOz6mrsI5H5Ice/view?usp=drivesdk

The demo runs on a free server, so the first load after a quiet period can take up to a minute.

## How it works
1. **Model:** a CNN (two conv layers, max pooling, linear head) trained on MNIST with random rotations and shifts. It scored 99.09% on the clean test set (Week 2) and 95.86% on a shifted/rotated test set (Week 3).
2. **Preprocessing:** a sketchpad drawing is converted to look like an MNIST digit: colors inverted (white digit on black), cropped to the strokes, stroke thickness adjusted, resized so the longest side is 20 px, and centered in a 28×28 image by center of mass.
3. **Prediction:** the image is normalized with the training mean and std, and the softmax of the model's output gives the top-3 digits with confidence.
4. **Deployment:** for the small free server, the trained PyTorch weights were exported to `model_weights.npz` and the forward pass was re-implemented in NumPy. I checked it against the PyTorch model: same predictions, maximum difference about 1e-6.

## Limitations
Very thick or very small drawings can lower accuracy, and a small CNN trained on MNIST sometimes misreads unusual handwriting.

## Files
- `app.py`: the Gradio app (preprocessing, prediction, interface)
- `model_weights.npz`: trained CNN weights
- `requirements.txt`: dependencies
- `week4.ipynb`: notebook where I built and tested the pipeline
