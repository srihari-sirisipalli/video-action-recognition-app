# Video Action Recognition App

A desktop application that classifies the action shown in a video file. It uses Tkinter for the window, OpenCV to read frames and the I3D (Inflated 3D ConvNet) model from TensorFlow Hub, trained on the Kinetics-400 dataset, to predict the action label.

## Requirements

- Python 3 with Tkinter (Tkinter ships with the standard Python installers)
- The packages listed in `requirements.txt`: `opencv-python`, `numpy`, `tensorflow`, `tensorflow-hub`
- An internet connection on first run, to download the I3D model and the Kinetics-400 label map

## Installation

```bash
pip install -r requirements.txt
```

## Usage

1. Start the application:
   ```bash
   python app.py
   ```
2. The window "Video Action Recognition App" opens.
3. Click "Select Video" and choose a `.mp4` or `.avi` file. The selected path appears below the button.
4. Click "Start Recognition".
5. The predicted action appears next to "Recognized Action".

![Application window](https://github.com/srihari-sirisipalli/video-action-recognition-app/assets/67143581/105a01af-7d5a-42dc-b729-41104f407d85)

## How it works

- The I3D model is loaded from TensorFlow Hub at startup.
- The Kinetics-400 action labels are downloaded from the DeepMind kinetics-i3d repository.
- Frames are read from the selected video with OpenCV and passed to the model, which returns the most likely of the 400 action classes.

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgments

- I3D model on TensorFlow Hub: [https://tfhub.dev/deepmind/i3d-kinetics-400/1](https://tfhub.dev/deepmind/i3d-kinetics-400/1)
- Kinetics-400 label map: [https://github.com/deepmind/kinetics-i3d/blob/master/data/label_map.txt](https://github.com/deepmind/kinetics-i3d/blob/master/data/label_map.txt)
