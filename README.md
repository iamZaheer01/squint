# Squint

**A small convolutional neural network (CNN) in PyTorch that recognises what's in a tiny 32×32 picture.**

At 32×32 pixels, even people have to squint. This network looks at one of these thumbnails and picks one of 10 answers: airplane, automobile, bird, cat, deer, dog, frog, horse, ship or truck.

I built it while learning CNNs, as the next step after [Twinfire](https://github.com/iamZaheer01/twinfire), my first neural network project.

## Result

**78.9% accuracy** on 10,000 test images the network never trained on. Random guessing would get 10%.

## Fixing the overfitting

My first version memorised its training images: it got 95% of them right, but only 75% of new ones. These changes closed most of that gap:

- **Data augmentation:** training images are randomly shifted and flipped, so the network rarely sees the exact same picture twice.
- **Dropout:** 30% of the neurons in the first linear layer are switched off at random during training.
- **Validation set:** 5,000 training images are held back to pick the best epoch, so the test images are only used once, at the end.
- **Longer training:** 20 epochs instead of 10.

| | First version | Now |
|---|---|---|
| Accuracy on training images | 94.9% | 83.3% |
| **Accuracy on test images** | 74.8% | **78.9%** |
| Gap | 20.1 points | 4.4 points |

Both versions were trained from scratch with the same random seed.

![Training and validation loss over 20 epochs](images/loss.png)

Training loss sits above validation loss for most of the run because augmentation and dropout make training harder, and both are off during validation.

## How it works

Three convolution blocks find patterns in the image. Each block uses more filters than the last and halves the picture size. Two linear layers then turn those patterns into an answer.

| Step | Output size |
|---|---|
| Input image | 3 × 32 × 32 |
| Conv (32 filters) + ReLU + max pool | 32 × 16 × 16 |
| Conv (64 filters) + ReLU + max pool | 64 × 8 × 8 |
| Conv (128 filters) + ReLU + max pool | 128 × 4 × 4 |
| Flatten | 2,048 |
| Linear + ReLU + dropout | 256 |
| Linear | 10 classes |

The network has 620,362 trainable parameters. It trains with Adam and cross-entropy loss, in batches of 64, on 45,000 images. The best epoch's weights are saved to `best_model.pt`.

## Run it

```bash
git clone https://github.com/iamZaheer01/squint.git
cd squint
pip install -r requirements.txt
jupyter notebook CNN_for_CIFAR10.ipynb
```

Run all cells. The first run downloads CIFAR-10 (about 170 MB) into `data/`. It runs on the CPU, so expect the 20 epochs to take a while.

## Limits

- The random seed is fixed at 42, but scores can still differ slightly on another computer or PyTorch version.
- I changed several things at once, so I can't say how much each one helped.
- This is a small network. Deeper designs such as ResNet score well above 90% on CIFAR-10.

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 colour images in 10 classes (50,000 to train, 10,000 to test). From Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009.

The code is under the [MIT License](LICENSE).
