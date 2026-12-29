# Squint

**A small convolutional neural network (CNN) in PyTorch that recognises what's in a tiny 32×32 picture.**

At 32×32 pixels, even people have to squint. This network looks at one of these thumbnails and picks one of 10 answers: airplane, automobile, bird, cat, deer, dog, frog, horse, ship or truck.

I built it while learning CNNs, as the next step after [Twinfire](https://github.com/iamZaheer01/twinfire), my first neural network project.

## Result

**74.7% accuracy** on 10,000 test images the network never trained on. Random guessing would get 10%.

## How it works

Three convolution blocks find patterns in the image. Each block uses more filters than the last and halves the picture size. Two linear layers then turn those patterns into an answer.

| Step | Output size |
|---|---|
| Input image | 3 × 32 × 32 |
| Conv (32 filters) + ReLU + max pool | 32 × 16 × 16 |
| Conv (64 filters) + ReLU + max pool | 64 × 8 × 8 |
| Conv (128 filters) + ReLU + max pool | 128 × 4 × 4 |
| Flatten | 2,048 |
| Linear + ReLU | 256 |
| Linear | 10 classes |

The network has 620,362 trainable parameters. It trains with Adam and cross-entropy loss, in batches of 64.

## Run it

```bash
git clone https://github.com/iamZaheer01/squint.git
cd squint
pip install -r requirements.txt
jupyter notebook CNN_for_CIFAR10.ipynb
```

Run all cells. The first run downloads CIFAR-10 (about 170 MB) into `data/`. It works without a GPU, just more slowly.

## Limits

- **The saved result probably took more than 10 epochs.** The training log starts at a loss of 0.76, while an untrained network starts near 2.30. The training cell was most likely run more than once, so a fresh 10-epoch run may score differently.
- **It is probably overfitting.** Training loss falls to 0.11, but test accuracy is 74.7%, which suggests it is partly memorising the training images. Data augmentation and dropout are the usual fixes.
- **The random seed is not fixed**, so scores change a little on each run.

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour images in 10 classes (50,000 to train, 10,000 to test). From Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.

The code is under the [MIT License](LICENSE).
