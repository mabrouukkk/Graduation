# AI-Powered Detection of Abnormal Driving Behaviour

A phone app records accelerometer, gyroscope and GPS while a vehicle is driven. A Python service turns each window of that data into a feature row, a trained classifier labels the window, and the prediction is written where a fleet manager can act on it. Fifteen models, a dummy baseline included, were compared on the engineered features, and Random Forest came out best at 94.33% accuracy.

This was a two-person student project at MSA University, supervised by two academics. My contribution was the documentation, meaning the research paper write-up and the system documentation. The Team section below sets out who did what.

## What it demonstrates

- An end-to-end system rather than a notebook: a Flutter collection app, a MongoDB change-stream service, a feature pipeline, model serving, and a prediction store
- Feature engineering from raw signals: a fixed set of statistics computed per channel per window, across seven channels (accelerometer x/y/z, gyroscope x/y/z, speed)
- Systematic model comparison with PyCaret: 15 models scored on accuracy, precision, recall and F1, with the full table kept in `results/accuracy_results.xlsx`
- Real-time inference: change streams on every collection, buffered batches of 10 documents, a joblib model bundle, and predictions written back with their top three class probabilities
- A two-person student research project, written up as a paper in `docs/research-paper.pdf`

## Team

A two-person student project, supervised by two academics. The paper in `docs/research-paper.pdf` is the authority on the technical claims in this README.

| Name | Role | Affiliation |
|---|---|---|
| Mohamed Mabrouk | Student | Faculty of Computer Science, MSA University, Giza |
| Abdelrahman Abouelwafa | Student | Faculty of Computer Science, MSA University, Giza |
| Ayman Atia | Supervisor | HCI-LAB, Faculty of Computers and Artificial Intelligence, Helwan University; Faculty of Computer Science, MSA University |
| Mohamed Ashraf | Supervisor | Faculty of Computer Science, MSA University, Giza |

The paper lists all four as authors. The work itself was the two students'; the two supervisors guided it.

**What I did.** My part was the documentation. I led the research paper write-up and the system documentation, including the architecture and feature descriptions in this README. The Flutter collection app, the feature extraction scripts and the model comparison were built by my teammate, Abdelrahman Abouelwafa.

## Architecture

![System architecture](docs/system-architecture.png)

The figure is the design: a client collects sensor data, everything crosses an API gateway, and on the server side the data is preprocessed, classified, stored, and turned into a notification.

What is actually implemented in this repo, step by step:

1. **Collect.** `app/main.dart` is a Flutter app using `sensors_plus` and `geolocator`. It streams accelerometer and gyroscope events plus GPS position, and appends rows of gyro x/y/z, accelerometer x/y/z, latitude and longitude to `sensor_data.csv` on the device.
2. **Ingest.** Those rows end up in MongoDB. `src/main.py` connects to the database, treats each collection as its own stream, and watches it for new documents and for new collections.
3. **Window and extract features.** Every 10 documents form one window. Each of the seven channels in a window gets the same set of statistics, and the result is one feature row per window.
4. **Classify.** A single joblib bundle holds the model, the scaler, the label encoder and the feature names. The service runs the model on the feature row and also takes the class probabilities.
5. **Report.** The predicted label, a timestamp, and the top three class probabilities are written to the `user_predictions` collection.
6. **Notify.** The architecture figure puts a Notifications API here. In this repo the chain stops at writing the prediction, so delivering the alert to the fleet manager is the piece still to be wired up.

![App screen](screenshots/app-1.png)
![App screen](screenshots/app-2.png)

### The feature set

`src/sensor_features.py` computes 23 statistics per channel, which is 161 feature columns for the seven channels:

mean, min, max, median, standard deviation, coefficient of variation, peak to peak, 25th percentile, 75th percentile, interquartile range, skewness, kurtosis, signal power, root mean square, peak intensity, autocorrelation, trapezoidal integration, pitch angle, roll angle, signal magnitude area, signal vector magnitude, median crossings, and power spectral density.

`src/feature_extraction.py` is the smaller sibling: it takes one recording and writes a single row of per-column statistics, which is how the feature idea was checked before it became a pipeline.

## How to run it

Requirements: Python 3 with `pymongo`, `numpy`, `scipy` and `joblib`, a MongoDB instance, and Flutter for the app.

1. **Database.** Start MongoDB as a replica set. The service uses change streams, which a standalone `mongod` will not serve.
2. **Model bundle.** Put the joblib file next to `src/main.py`. It has to contain a dictionary with `model`, `scaler`, `label_encoder` and `feature_names`, because that is what the loader expects.
3. **Service.** Run `python src/main.py`. It processes every existing collection first, then keeps watching for new collections and new documents, batching 10 at a time, and writes each prediction to `user_predictions`.
4. **Features on a file.** Run `python src/sensor_features.py` with `input_without_target.csv` in place to produce `output_with_features.csv`, one row per window.
5. **Model comparison.** Open `notebook/model_selection.ipynb`, which installs PyCaret, loads `output_with_features.csv` with `target` as the label column, and runs `compare_models()` followed by a feature importance plot.
6. **App.** Run the Flutter app from `app/` on a phone, grant sensor and location permission, then start recording. Rows are appended to `sensor_data.csv` in the device downloads folder, falling back to the app documents folder when downloads is not available.

## Results

`results/accuracy_results.xlsx` is the PyCaret comparison behind the results section of the paper. Every number below is copied from it.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest | 0.9433 | 0.9150 | 0.9433 | 0.9244 |
| Logistic Regression | 0.9233 | 0.8822 | 0.9233 | 0.8967 |
| Ridge Classifier | 0.9200 | 0.8867 | 0.9200 | 0.8967 |
| Extra Trees | 0.9067 | 0.8800 | 0.9067 | 0.8788 |
| Naive Bayes | 0.8700 | 0.8278 | 0.8700 | 0.8417 |
| LightGBM | 0.8700 | 0.8233 | 0.8700 | 0.8389 |
| XGBoost | 0.8300 | 0.7800 | 0.8300 | 0.7911 |
| Linear Discriminant Analysis | 0.8133 | 0.7706 | 0.8133 | 0.7800 |
| Decision Tree | 0.7967 | 0.7311 | 0.7967 | 0.7522 |
| Gradient Boosting | 0.7933 | 0.7289 | 0.7933 | 0.7428 |
| Quadratic Discriminant Analysis | 0.6867 | 0.5883 | 0.6867 | 0.6211 |
| K Neighbors | 0.6600 | 0.5889 | 0.6600 | 0.6078 |
| AdaBoost | 0.5667 | 0.4375 | 0.5667 | 0.4680 |
| SVM, linear kernel | 0.4733 | 0.3389 | 0.4733 | 0.3750 |
| Dummy Classifier | 0.1900 | 0.0363 | 0.1900 | 0.0610 |

Random Forest is the best model on every metric that matters here, and it is also the model the service actually loads. Naive Bayes, the classifier the paper discusses at length, lands at 87%.

The spreadsheet also carries AUC, Cohen's kappa and MCC for each row.

### What the model classifies

The paper describes recordings of normal driving, sudden acceleration, hard braking and swerving. The labelled file shipped in `data/labeled_data.csv` is labelled by manoeuvre instead: left swerve, right swerve, aggressive lane change, aggressive take-over and zigzag, across 77 windows. `data/recorded_data.csv` holds the team's own recordings.

### Feature importance

Feature importance from the notebook, top five: `gyroz_median`, `accz_signal_vector_magnitude`, `accy_mean`, `gyroz_psd`, `accy_peak_to_peak`. Four of the five come from the gyroscope z axis, which is what you would expect if rotation is the strongest single signal in these manoeuvres.

![Feature extraction](docs/feature-extraction-graph.jpg)
![Swerving](docs/swerving-graph.jpg)

## What I would do next

- **Validate harder.** The table comes from a single split. Cross-validation and a held-out test set should come before quoting one accuracy number anywhere.
- **Try the sequence models the paper discusses.** The paper describes CNN and CNN-LSTM, but the notebook compares only the tabular PyCaret models. A model that reads the raw window as a time series is the natural next experiment, and it would test whether all that feature engineering is still buying anything.
- **Align the write-up with the code.** The service loads a Random Forest bundle, which matches the top of the table, while the narrative centres on Naive Bayes. One of them should move.
- **Make the real-time path survive.** Change streams need a replica set and a live connection. A polling fallback and a retry queue would keep the service honest through a database restart.
- **Deliver the notification.** The chain currently stops at `user_predictions`. Everything downstream of that, the push to the fleet manager and the reporting view, is still to build.
- **Collect more data.** `data/labeled_data.csv` holds 77 labelled windows, which is small for a multi-class problem. More drivers, more vehicles and more road types would do more for the model than another algorithm.

## Repository layout

```
README.md
src/main.py                  MongoDB change-stream service: window, features, model, predictions
src/feature_extraction.py    per-column statistics for a single recording
src/sensor_features.py       the full feature extractor, one row per window
app/main.dart                Flutter app: sensors_plus + geolocator, writes sensor CSV
notebook/model_selection.ipynb   PyCaret compare_models() over the engineered features
data/                        labelled_data.csv, recorded_data.csv, processed_data.csv, feature_extracted_output.csv
results/accuracy_results.xlsx    the model comparison table
docs/                        research-paper.pdf, system-architecture.png, feature-extraction-graph.jpg, swerving-graph.jpg
screenshots/                 app-1.png, app-2.png
```
