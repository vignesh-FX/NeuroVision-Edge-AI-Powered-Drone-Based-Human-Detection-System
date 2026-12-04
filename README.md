# NeuroVision — Edge AI Drone Human Detection

YOLOv8 workflow for creating a small synthetic object detection dataset,
training a model, and running image inference. The synthetic renderer is a
development aid; real, representative, correctly labeled aerial imagery is
needed for meaningful field performance.

## Requirements

Python 3.10 or 3.11 is recommended. Install a PyTorch build appropriate for
your machine from the [official PyTorch selector](https://pytorch.org/get-started/locally/),
then install this project's dependencies:

```bash
python -m pip install -r requirements.txt
```

Do not force-reinstall Torch or pin `torchvision` independently: the correct
Torch/TorchVision pairing depends on the Python version and CUDA runtime.

## Cutouts and data generation

Place transparent PNG cutouts in these folders (one or more per class):

```text
cutouts/
  person/*.png
  phone/*.png
  hand_wave/*.png
```

Then generate 50 samples with a repeatable random seed:

```bash
python neurovision.py generate --samples 50 --seed 42
```

Each PNG should depict only the class named by its folder. Generated images
and YOLO-format labels are written to `dataset/{train,val}/{images,labels}`.
Cutouts, generated datasets, and model weights are excluded from Git.

## Train

```bash
python neurovision.py train --epochs 10
```

The pretrained `yolov8n.pt` weights are fetched by Ultralytics when needed.
The trained model is saved under `drone_detection/disaster_detection/weights/`.

## Run inference on an image

```bash
python neurovision.py detect path/to/image.jpg \
  --model drone_detection/disaster_detection/weights/best.pt \
  --output prediction.jpg
```

To use the webcam interactively, run `python webcam.py --model PATH_TO_MODEL`.
On Google Colab, camera capture must be initiated from a notebook cell with the
browser camera permission granted; the same `DroneDetector.predict(frame)` API
can process the captured OpenCV frame.
