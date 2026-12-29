# Handwritten digit recognition

A small convolutional network that reads handwritten digits, trained from scratch on MNIST in jpg form. No pretrained weights, no augmentation, just the plain pipeline: folder walk, generators, three convolutional blocks, early stopping, confusion matrix and per-digit report.

## The data

Kaggle's [MNIST as .jpg](https://www.kaggle.com/datasets/scolianni/mnistasjpg), 42,000 images in ten folders named 0 to 9. The notebook builds a dataframe of file paths and labels, then splits it 80/10/10, stratified: 33,600 training, 4,200 validation, 4,200 test images. The files are jpgs, so they are read as 28x28 with three channels rather than the single channel of the original MNIST arrays.

## The model

```
Conv2D 32 (3x3, relu) -> MaxPool 2x2
Conv2D 64 (3x3, relu) -> MaxPool 2x2
Conv2D 64 (3x3, relu) -> Flatten
Dense 128 (relu) -> Dense 64 (relu) -> Dense 10 (softmax)
```

Adamax at 0.001, categorical cross-entropy, batch size 64, up to 100 epochs with EarlyStopping on `val_loss` (patience 5, best weights restored).

## Results

| Split | Accuracy |
| --- | --- |
| Train | 99.9% |
| Validation | 98.5% |
| Test | 98.7% |

Every digit lands at an f1 of 0.98 or 0.99. The weakest precision is 7 at 0.96, and the weakest recall is 2 and 3 at 0.97. The confusion matrix and the full report are in the notebook.

## Running it

```bash
pip install -r requirements.txt
```

Download the dataset from Kaggle, then set `data_dir` in the second cell to the folder that holds the 0 to 9 directories. The rest of the notebook runs top to bottom. In the recorded run each epoch took about 35 seconds on a GPU, and early stopping stopped it well before the 100-epoch limit.

## Files

- `minist-digit-recognition.ipynb`: the pipeline, start to finish
- `requirements.txt`
