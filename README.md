# GeoGuessr AI

A computer vision model that predicts the geographic location (U.S., with some Canada/Mexico coverage) of a street-view-style image — essentially an AI player for [GeoGuessr](https://www.geoguessr.com/).

Built as the final project for EECS 442 (Computer Vision), University of Michigan.

**Team:** Ashton Thomas, Claire O'Neill, Sushrita Rakshit, Emre Hayir

## Approach

- **Model:** a pretrained ResNet-50 backbone with the final convolutional block (`layer4`) unfrozen and fine-tuned, feeding into a custom fully-connected head that regresses directly to continuous `(longitude, latitude)` coordinates — not a fixed set of location classes.
- **Loss:** a custom geographic MSE loss (`CustomGeoMSELoss`) that applies extra penalty weight to errors in specific longitude/latitude ranges, to discourage the model from collapsing predictions toward the most common regions in the training data.
- **Data:** ~61,000 street-view images, collected and geotagged via automated data-collection scripts (`data_finding.py`, `generate_images.py`).
- **Evaluation:** haversine (great-circle) distance between predicted and true coordinates, plus a GUI tool (`gui.py`) for visually inspecting individual predictions against ground truth on a U.S. map.

Reached ~90% state-level accuracy on U.S. locations.

An earlier TensorFlow/Keras approach (`Old_Code/`) was explored and abandoned in favor of the PyTorch/ResNet-50 pipeline described above.

## Tech Stack

Python, PyTorch, torchvision, TensorFlow/Keras (early exploration), NumPy, pandas, Matplotlib
