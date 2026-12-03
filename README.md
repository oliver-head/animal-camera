# Animal Camera

An animal-detecting camera app for a science fair project. Pick an animal, start the camera, and it draws boxes around detections and saves photos automatically.

It uses a pretrained YOLO model through [Ultralytics](https://docs.ultralytics.com/) and OpenCV. The model recognizes birds, cats, dogs, horses, sheep, cows, elephants, bears, zebras, and giraffes. You can pick one or watch for all of them. It won't recognize every animal and can sometimes miss an animal or identify something incorrectly.

## Setup

Install Python 3.10 or newer, then open a terminal in this folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python animal_camera.py
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. On Linux, you may need to install your system's Tkinter package (often `python3-tk`) too.

The first run downloads the model, so it needs an internet connection. Allow camera access if your computer asks. Photos save in the `photos` folder next to the script, with a 10-second gap between pictures while an animal is detected. Photos stay on your computer and aren't included in Git.

Stop the camera before changing the selected animal. The app uses the default camera (camera 0).
