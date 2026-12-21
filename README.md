# Arabic Handwritten Digit Recognition

The goal is to predict the value of one handwritten Eastern Arabic digit (٠ ١ ٢ ٣ ٤ ٥ ٦ ٧ ٨ ٩) per image.

## Live recognition

Open [project.ipynb](project.ipynb) from the repository root and start at
**Section 7**. Install the packages with `python -m pip install -r requirements.txt`
in the notebook's Python environment, then restart the kernel if it was already
running. The demo loads [the saved RBF SVM](models/svm.joblib) without training
or downloading the dataset. Keep [live_demo.py](live_demo.py) and
[preprocessing.py](preprocessing.py) alongside the notebook.

1. Run both cells in Section 7.1 to load the classifier and prediction functions.
2. Run Section 7.2 and select **Choose images**. Pick one or more PNG or JPEG
   files, each containing one isolated digit. Use the image menu to review them.
3. For a file path instead, run `prediction = predict_digit("digit.png")` after
   Section 7.1. This also works without interactive widgets.
4. To draw directly, run Section 7.4 in a notebook viewer with `ipycanvas`
   support. Release the pointer to predict and clear the pad between digits.

The result shows the original image, the 28 × 28 input, the predicted class
and its Eastern Arabic numeral. The SVM reports pairwise wins out of nine.
These votes have no calibrated probability interpretation. The demo does
not write image files. Clear private previews and widget state before sharing
a saved notebook.

## Prepare the dataset

We use [MADBase from the American University in Cairo](https://datacenter.aucegypt.edu/shazeem/),
created by Sherif Abdelazeem and Ezzat El-Sherif. The original archives contain
70,000 grayscale images from 700 writers. Each writer contributed ten examples
of each digit. The filenames identify the writer, repetition and digit.

Run these commands from the project root with Python 3.10 or newer. The script
uses the built-in Windows `tar.exe` (bsdtar). On Linux install `libarchive-tools`.

```sh
python -m pip install -r requirements.txt
python dataset.py
```

The first run downloads the two AUC archives into `data/raw/` and checks their
SHA-256 digests. Subsequent runs reuse those files. The script verifies image
dimensions, grayscale format, nonblank pixels and complete writer records.
It saves three NumPy archives under `data/` and regenerates the preview below.

![Five training writers, one row per writer and one column per digit](results/madbase_samples.png)

## Explore the data

Open [project.ipynb](project.ipynb) in VS Code with the Jupyter extension or
in JupyterLab. Select the Python environment with the requirements installed,
then run all cells from the project root. For a browser session, install
JupyterLab with `python -m pip install jupyterlab` and start it with
`python -m jupyterlab project.ipynb`.

The first section audits the original archives, verifies that the saved splits
share no writers or pixel patterns, and compares the training classes.
It prepares the splits if they are missing. Figures in [results/eda](results/eda/)
show class counts, handwriting from five writers, dark pixel coverage and
strokes touching the image border. Only the final evaluation reads volunteer data.

## Preprocess digit images

Section 2 of [project.ipynb](project.ipynb) uses [preprocessing.py](preprocessing.py)
to prepare training, validation and test features. Native MADBase images keep
their 28 × 28 layout. We infer polarity from each image border and scale the
ink to float32 values from 0 to 1. The notebook retains the raw images and
provides both normalized grids and 784-column matrices. Only the training
split is used to inspect the target digit size and center.

For one isolated digit on plain paper, the same functions accept a PNG or JPG.
Non-native sizes are converted to a 28 × 28 canvas with the longer side of the
digit scaled to 20 pixels. See the [preprocessing examples](results/preprocessing/).

```python
from preprocessing import preprocess_image

features = preprocess_image("digit.png")  # (1, 784)
```

## Logistic Regression

Section 3 of [project.ipynb](project.ipynb) fits four multinomial Logistic
Regression models with L2 regularization on 49,943 training images. We choose
the highest validation macro F1 across 9,989 images from 100 different writers.
The selected model (`C=0.1`) reached 97.03% validation accuracy and 0.9703
macro F1. The official test and volunteer sets remain reserved for final evaluation.

The [validation results](results/logistic_regression/) include timings, per-class
metrics, the confusion matrix, example errors and pixel weights. Running the
notebook recreates the model and results. To predict without retraining, install
the pinned scikit-learn version in `requirements.txt` and load the trusted model
from the project root.

```python
import joblib
from preprocessing import preprocess_image

model = joblib.load("models/logistic_regression.joblib")
probabilities = model.predict_proba(preprocess_image("digit.png"))[0]
index = probabilities.argmax()
label = int(model.classes_[index])
print(label, "٠١٢٣٤٥٦٧٨٩"[label], f"{probabilities[index]:.1%}")
```

## Support Vector Machine

Section 4 of [project.ipynb](project.ipynb) compares a linear SVM and three RBF
configurations using the same training and validation writers as Logistic
Regression. Every fit uses the full training set, so running all four can take
several minutes on a CPU. The notebook selects by validation macro F1 and saves
the fitted classifier as `models/svm.joblib`. The selected RBF model with
`C = 10` and `gamma ≈ 0.016945` reached 98.85% accuracy and 0.9885 macro F1 on
9,989 validation images.

The [SVM results](results/svm/) include kernel settings, validation scores, fit
and prediction times, support vectors by class, a confusion matrix and example
errors. The single-image timing comparison excludes file loading and preprocessing.
The model uses pairwise voting with probability calibration disabled.

```python
import joblib
from preprocessing import preprocess_image

svm = joblib.load("models/svm.joblib")
label = int(svm.predict(preprocess_image("digit.png"))[0])
print(label, "٠١٢٣٤٥٦٧٨٩"[label])
```

## Neural network (MLP)

Section 5 of [project.ipynb](project.ipynb) trains three multilayer perceptrons
for 25 epochs each on the same training writers. It compares one and two hidden
layers and two learning rates. The highest validation macro F1 came from the
784 → 128 → 64 → 10 network with ReLU, Adam and a learning rate of 0.0005.
At epoch 25 it reached 98.50% validation accuracy and 0.9850 macro F1.

The [MLP results](results/mlp/) include per-epoch training and validation curves,
configuration scores, a confusion matrix, error examples and a comparison of
all three model families. The softmax score below is an uncalibrated estimate.

```python
import joblib
from preprocessing import preprocess_image

mlp = joblib.load("models/mlp.joblib")
scores = mlp.predict_proba(preprocess_image("digit.png"))[0]
index = scores.argmax()
label = int(mlp.classes_[index])
print(label, "٠١٢٣٤٥٦٧٨٩"[label], f"{scores[index]:.1%}")
```

## Final evaluation

Section 6 of [project.ipynb](project.ipynb) runs independently with the saved
classifiers, validation score tables and prepared MADBase test split. Run
`python dataset.py` first if the split is missing. Start at Section 6 to
evaluate the saved models without training them again.

| Saved classifier | MADBase accuracy | MADBase macro F1 | Volunteer accuracy | Volunteer macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 9,659/10,000 (96.59%) | 0.9659 | 48/50 (96%) | 0.9568 |
| RBF SVM | 9,858/10,000 (98.58%) | 0.9858 | 50/50 (100%) | 1.0000 |
| MLP | 9,831/10,000 (98.31%) | 0.9831 | 50/50 (100%) | 1.0000 |

The RBF SVM led on validation macro F1 and had the highest MADBase test
accuracy. The MLP was faster for batch prediction. Both recognized every
digit in five on-screen submissions. These results cover a small set of
drawings, and performance on photographs remains unmeasured.

The [final results](results/final/) include separate comparison tables,
per-digit scores, confusion matrices, timings and example MADBase errors.
The volunteer evaluation requires the private `external_test/labels.csv` and
matching images. Without the labels the notebook skips those computations.
Individual volunteer predictions and error sheets stay in the Git-ignored
`data/final-private/` folder.

## Split and duplicate policy

| Split | Images | Writers | Use |
| --- | ---: | ---: | --- |
| Training | 49,943 | 500 | Fit preprocessing and models |
| Validation | 9,989 | 100 | Tune settings and select a model |
| Official test | 10,000 | 100 | Final evaluation |

The official training pool contains 60,000 images. We keep the first occurrence
of each pixel pattern, removing 56 repeated rows. We also exclude 12 distinct
patterns that occur in the test set. These checks compare raw pixels only.
Identical pixels can occur naturally, especially for simple strokes.
The official test set stays unchanged, including one repeated row.

We reserve 100 of the 600 training writers for validation using random seed 42.
No writer or exact pixel pattern appears in more than one split.

```python
from dataset import load_split

X_train, y_train, train_writers = load_split("train")
X_val, y_val, val_writers = load_split("validation")
```

Images have shape `(N, 28, 28)` and use `uint8` pixels with dark ink on a
white background. Labels are integers from 0 to 9. Use `load_split("test")`
only for final evaluation.

## External handwriting collection

The public repository contains the collection tools and blank directories.
Volunteer images, labels, review sheets and access keys stay private. On a
fresh clone, run `python collect.py` to initialize an empty labels file and
check the local counts. The MADBase preparation step works independently.

### On-screen collection

Open the [private review dashboard](https://bi-khattak-review-253.shadow-6431.chatgpt.site/)
with the owner's ChatGPT account. It checks for complete submissions every five
seconds while visible. Click a sample to enlarge it, then use the left and right
keys to move between digits. The dashboard counts submitted sets before local
duplicate checks. Each set ID matches the corresponding local filename prefix.
Keep the separate [dashboard](sites/dashboard/) Site restricted to the owner.
The public drawing page and the dashboard share a server-side signing secret
for short-lived read access. Neither site embeds the private download key in HTML.

Send the complete invitation link to five different people. Ask each person
to use their own phone, write the ten digits naturally, review the labels and
submit once. The same invitation works for everyone. The site stores anonymous
strokes online even while this computer is off. Anyone with the full link can
submit. The shared link cannot establish that five separate people participated.

Double-click **Sync handwriting.cmd** or run `python sync_handwriting.py` to
download all new sets. For automatic checks every minute, use
`python sync_handwriting.py --watch`. It stops at five imported online sets
or after 24 hours. The site still accepts further sets up to 50 submissions.
Rerun the one-time sync to include them.

Each online submission gets an anonymous ID such as `S001`. The importer draws
each digit on a white 512 × 512 canvas, saves ten grayscale PNG files under
`external_test/images/` and updates `external_test/labels.csv`. Check the
labeled contact sheets in `collection/reviews/` against the handwritten marks.
Only use verified images for external evaluation. Never use them for training,
tuning, preprocessing decisions or model selection.

Keep `data/collector.json` private. It holds the site URL, invitation code and
private download key. To recover just the invitation, run the following command
from the project folder.

```sh
python -c "import json; c=json.load(open('data/collector.json')); print(c['url']+'/#'+c['invite'])"
```

This repository includes source snapshots of the [collector](sites/collector/)
and [dashboard](sites/dashboard/). Each has its own build instructions.
Hosting project IDs are placeholders. For a separate deployment, configure
the two origins in the Workers, dashboard page and sync script, and replace
the placeholders with your own project IDs. Set the same `REVIEW_SIGNING_KEY`
secret on both sites. Set independent `DRAW_INVITE` (24 lowercase hexadecimal
characters) and `DRAW_EXPORT` secrets on the collector. Only the owner should
create `data/collector.json`, with `url` set to the collector origin, `invite`
set to the invitation code, and `export` set to the download key.

Include the verified PNGs and labels when packaging the private course submission.

### Optional paper collection

Send the [Arabic photo guide](collection/handwriting-guide.png) to five different
people who agree to have their handwriting included in the course submission.
Each person writes all ten digits in their natural style on blank paper, with
wide gaps, no boxes and no names. From left to right, the first row contains
digits 0 through 4 and the second contains 5 through 9. A phone photo taken
directly above the sheet is enough. Crop out the table and paper edges.

Save the five photos locally as `collection/photos/1.jpg` through `5.jpg`.
Use a different anonymous writer number for each person. Run from the project root
with the actual extension of each file.

```sh
python collect.py collection/photos/1.jpg --writer 1
python collect.py collection/photos/2.jpg --writer 2
python collect.py collection/photos/3.jpg --writer 3
python collect.py collection/photos/4.jpg --writer 4
python collect.py collection/photos/5.jpg --writer 5
```

The tool uses whitespace between the two rows and five columns to infer labels
from position. Review the sheet in `collection/reviews/` before typing `YES`.
Each crop must show exactly one complete handwritten digit matching its label.
If both rows start on the right, rerun with `--rtl`. If a crop is clipped or
includes another mark, decline the save and straighten or retake the photo.
Use `--preview` to generate a review sheet without saving any samples.

Each confirmed photo adds ten PNGs in `external_test/images/` and ten rows to
`external_test/labels.csv`. Run `python collect.py` to check the counts.
The goal is at least 50 images, five distinct people and five examples per digit.
Writer IDs alone cannot verify that the people are distinct. Keep the samples
for external evaluation only. Never use them for training, tuning or model selection.
