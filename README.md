# SGED AKA RGB-E Gesture Authentication Dataset
Spiking Gesture Emotion Dataset
 ![](./SGED-Title.png)

This is a dataset for multimodal emotion recognition recorded with DAVIS346. In particular, it refers to video stream data and event stream data. By integrating the semantic information of video frame data and the dynamic information of event stream data, we can better capture the emotional tendency transferred by human gestures. It can promote the development of event flow information processing technology.

## Dataset Description
Different postures that can convey positive, negative and neutral emotions were selected and volunteers were recruited for data collection. In order to enhance the diversity of data, we set different collection scenarios.
![](./SGED-example.png)

The above figure shows three samples from the data set. The first column is a video image of a certain frame, the second column represents the evolution of the event color from yellow to blue over time, and the third column is an event with different polarity. Blue represents the positive polarity of the event, and red represents the negative polarity of the event.

## Data Format and usage
In order to protect the privacy of volunteers, we adopted a questionnaire survey to decide the degree of the released dataset (whether to issue data containing facial information of volunteers).

According to the survey results, we published the original data of some volunteers, while the data of other volunteers were published in our own format.

In order to protect the privacy of facial information, for volunteers who do not want to be disclosed, we directly use the pre-training deep learning model to extract feature vectors to replace the original data.

The original data is the data output by the camera (the file suffix is aedat4). We have given the annotation text of the fixed event stream.

ALL the data can be download from https://pan.baidu.com/s/1-xHKwlcK7E4xbBljKWL7Lg
Extraction code：1s9x


### Original data format and usage

The original data is stored in `.aedat4` format, which is the native output format of the DAVIS346 camera. You can use the `dv` Python library to read these files.

**Installation:**
```bash
pip install dv
```

**Reading video frames from aedat4:**
```python
from dv import AedatFile
import numpy as np

aedat_path = "path/to/your/file.aedat4"

# Read frames
with AedatFile(aedat_path) as f:
    for frame in f['frames']:
        # frame.image contains the frame data (numpy array)
        frame_data = frame.image  # shape: (260, 346, 3) for DAVIS346COLOR
        # frame.timestamp contains the timestamp of the frame
        timestamp = frame.timestamp
        # process the frame...
```

**Reading event stream from aedat4:**
```python
from dv import AedatFile
import numpy as np

aedat_path = "path/to/your/file.aedat4"

with AedatFile(aedat_path) as f:
    events_data = f['events']
data = events_data.numpy()
events = np.hstack([packet for packet in data])

# events is a structured numpy array with fields:
#   timestamp: event timestamp in microseconds
#   x: x coordinate (0-345 for DAVIS346)
#   y: y coordinate (0-259 for DAVIS346)
#   polarity: event polarity (0 for OFF, 1 for ON)
```

**Reading both frames and events together:**
```python
from dv import AedatFile
import numpy as np

aedat_path = "path/to/your/file.aedat4"

with AedatFile(aedat_path) as f:
    # Get frame dimensions
    height, width = f['frames'].size  # (260, 346) for DAVIS346

    # Read all events
    events_data = f['events'].numpy()
    events = np.hstack([packet for packet in events_data])

    # Iterate through frames
    for frame in f['frames']:
        frame_img = frame.image
        frame_ts = frame.timestamp
        # process...
```

### Processed data and usage

After processing, the dataset is provided in multiple formats stored as Python pickle (`.pkl`) files. There are three main types of processed data:

#### 1. Event-only Data (`events/` folder)

Each `.pkl` file contains a list of sample dictionaries. The file naming convention is `person_{person_id}_{dv_id}.pkl`, where `person_id` ranges from 1 to 10 and `dv_id` ranges from 1 to 20.

**Data structure for each sample (dictionary):**
| Key | Type | Description |
|-----|------|-------------|
| `id` | int | Unique sample ID |
| `label` | str | Gesture/emotion class label (0-9, '9' is 'other' class) |
| `len` | int | Number of video frames in this sample |
| `condition` | int | Recording condition (0 or 1) |
| `events` | structured numpy array | Event stream data |

**Events array fields:**
| Field | dtype | Description |
|-------|-------|-------------|
| `timestamp` | int64 | Event timestamp in microseconds |
| `x` | int16 | X coordinate (0-345) |
| `y` | int16 | Y coordinate (0-259) |
| `polarity` | int8 | Event polarity (0 = OFF/negative, 1 = ON/positive) |

**Loading and using event data:**
```python
import pickle as pkl
import numpy as np

# Load a single pkl file
pkl_path = "./events/person_1_1.pkl"
sample_list = pkl.load(open(pkl_path, 'rb'))

print(f"Number of samples in file: {len(sample_list)}")

# Access a sample
sample = sample_list[0]
print(f"Sample ID: {sample['id']}")
print(f"Label: {sample['label']}")
print(f"Number of frames: {sample['len']}")
print(f"Condition: {sample['condition']}")
print(f"Events shape: {sample['events'].shape}")

# Access event data
events = sample['events']
print(f"First event - timestamp: {events[0]['timestamp']}, x: {events[0]['x']}, y: {events[0]['y']}, polarity: {events[0]['polarity']}")

# Count positive and negative events
num_pos = np.sum(events['polarity'] == 1)
num_neg = np.sum(events['polarity'] == 0)
print(f"Positive events: {num_pos}, Negative events: {num_neg}")

# Calculate time duration
time_duration = events[-1]['timestamp'] - events[0]['timestamp']
print(f"Time duration: {time_duration} microseconds")
```

**Loading all event data:**
```python
import pickle as pkl
import os

datasets = []
for person_id in range(1, 11):
    for dv_id in range(1, 21):
        path = f"./events/person_{person_id}_{dv_id}.pkl"
        sample_list = pkl.load(open(path, 'rb'))
        datasets += sample_list

print(f"Total number of samples: {len(datasets)}")
```

#### 2. Frame + Event Data (`frames_events/` folder)

This format includes both video frames and event data. The structure is the same as event-only data but with an additional `frames` field.

**Data structure for each sample (dictionary):**
| Key | Type | Description |
|-----|------|-------------|
| `id` | int | Unique sample ID |
| `label` | str | Gesture/emotion class label |
| `len` | int | Number of video frames |
| `condition` | int | Recording condition (0 or 1) |
| `frames` | numpy array | Video frames, shape: (N, 260, 346, 3) |
| `events` | structured numpy array | Event stream data |

**Loading and using frame+event data:**
```python
import pickle as pkl
import numpy as np
import cv2

# Load a pkl file
pkl_path = "./frames_events/person_1_1.pkl"
sample_list = pkl.load(open(pkl_path, 'rb'))

sample = sample_list[0]

# Access frames
frames = sample['frames']  # shape: (N, 260, 346, 3)
print(f"Frames shape: {frames.shape}")
print(f"Number of frames: {sample['len']}")

# Access a specific frame (BGR format, same as OpenCV)
first_frame = frames[0]  # shape: (260, 346, 3)

# Display a frame (optional)
# cv2.imshow('Frame', first_frame)
# cv2.waitKey(0)

# Access events
events = sample['events']
print(f"Number of events: {len(events)}")
```

#### 3. Frame Feature Data (`frame_features/` folder)

For volunteers who prefer not to disclose their facial information, we provide pre-extracted features instead of raw frame data. Features are extracted using the EfficientNet network at two layers (b0 and b7).

The data is split into three files:
- `train_features.pkl` - Training set features
- `val_features.pkl` - Validation set features
- `test_features.pkl` - Test set features

**Data structure:**
- `fea_dic` (dictionary): Keys are sample IDs (int), values are feature arrays
  - Feature array shape: `(N, 2, 1000)`
    - `N`: number of frames in the sample (varies per sample)
    - `2`: two EfficientNet layers (index 0 = b0, index 1 = b7)
    - `1000`: feature dimension for each layer

**Loading and using frame features:**
```python
import pickle as pkl
import numpy as np

# Load feature files
train_fea = pkl.load(open('./frame_features/train_features.pkl', 'rb'))
val_fea = pkl.load(open('./frame_features/val_features.pkl', 'rb'))
test_fea = pkl.load(open('./frame_features/test_features.pkl', 'rb'))

print(f"Training samples: {len(train_fea)}")
print(f"Validation samples: {len(val_fea)}")
print(f"Test samples: {len(test_fea)}")

# Merge all features into one dictionary
all_fea = {}
all_fea.update(train_fea)
all_fea.update(val_fea)
all_fea.update(test_fea)

# Access features for a specific sample
sample_id = 1  # replace with your sample ID
if sample_id in all_fea:
    features = all_fea[sample_id]
    print(f"Feature shape: {features.shape}")  # (N, 2, 1000)
    print(f"Number of frames: {features.shape[0]}")

    # EfficientNet-B0 features (index 0)
    enb0_features = features[:, 0, :]  # shape: (N, 1000)
    # EfficientNet-B7 features (index 1)
    enb7_features = features[:, 1, :]  # shape: (N, 1000)

    # Average pooling over time to get a single feature vector
    avg_enb0 = np.mean(enb0_features, axis=0)  # shape: (1000,)
    max_enb0 = np.max(enb0_features, axis=0)    # shape: (1000,)
```

**Using features with event data (combined usage):**
```python
import pickle as pkl
import numpy as np

# Load event data for labels and metadata
event_path = "./events/person_1_1.pkl"
sample_list = pkl.load(open(event_path, 'rb'))

# Load all frame features
all_fea = pkl.load(open('./frame_features/train_features.pkl', 'rb'))
val_fea = pkl.load(open('./frame_features/val_features.pkl', 'rb'))
test_fea = pkl.load(open('./frame_features/test_features.pkl', 'rb'))
all_fea.update(val_fea)
all_fea.update(test_fea)

# Match features with samples
for sample in sample_list:
    sample_id = sample['id']
    label = sample['label']

    if sample_id in all_fea:
        features = all_fea[sample_id]  # shape: (N, 2, 1000)
        # Use features with the sample's label for training/inference
        # ...
```

#### 4. Label Information

**Gesture/Emotion Classes (9 classes + 'other'):**
- Label `'0'`, `'5'`: Positive emotions
- Label `'1'`, `'4'`, `'6'`, `'7'`, `'8'`: Neutral emotions
- Label `'2'`, `'3'`: Negative emotions
- Label `'9'`: Other (can be filtered out for 3-class or 9-class tasks)

**3-class mapping function:**
```python
def get_three_label(num):
    """Map 9-class labels to 3-class (positive/neutral/negative)"""
    if num in [0, 5]:
        return 0    # Positive
    elif num in [1, 4, 6, 7, 8]:
        return 1    # Neutral
    elif num in [2, 3]:
        return 2    # Negative
```

**Filtering out 'other' class:**
```python
def filter_samples_remove_nine(datasets):
    """Remove samples with label '9' (other class)"""
    filtered = []
    for sample in datasets:
        if sample['label'] != '9':
            filtered.append(sample)
    return filtered
```

#### 5. Data Splitting

The dataset supports multiple splitting strategies:

**Within-person split (8:1:1):**
```python
def split_within_person():
    train_list = []
    val_list = []
    test_list = []
    for person_id in range(1, 11):
        for dv_id in range(1, 21):
            path = f'person_{person_id}_{dv_id}.pkl'
            if dv_id in [9, 19]:
                val_list.append(path)
            elif dv_id in [10, 20]:
                test_list.append(path)
            else:
                train_list.append(path)
    return train_list, val_list, test_list
```

**Cross-person (leave-one-person-out) split:**
```python
def split_crossval_test(test_id, val_id):
    train_list = []
    val_list = []
    test_list = []
    for person_id in range(1, 11):
        for dv_id in range(1, 21):
            path = f'person_{person_id}_{dv_id}.pkl'
            if person_id == val_id:
                val_list.append(path)
            elif person_id == test_id:
                test_list.append(path)
            else:
                train_list.append(path)
    return train_list, val_list, test_list
```

#### 6. Event-to-Frame Conversion

Events can be converted to frame representations for CNN-based models. Here's an example of converting events to fixed-number frames:

```python
import numpy as np

def convert_events_to_dict(events):
    """Convert structured event array to dictionary format"""
    return {
        't': events['timestamp'].astype(np.int64),
        'x': events['x'].astype(np.int16),
        'y': events['y'].astype(np.int16),
        'p': events['polarity'].astype(np.int8)
    }

def integrate_events_to_frames(events_dict, frames_num=12, H=260, W=346):
    """
    Integrate events into a fixed number of frames by event count.
    Returns shape: (frames_num, 2, H, W) where channel 0=OFF polarity, channel 1=ON polarity
    """
    N = len(events_dict['t'])
    di = N // frames_num
    frames = np.zeros([frames_num, 2, H, W])

    for i in range(frames_num):
        j_l = i * di
        j_r = j_l + di if i < frames_num - 1 else N

        x = events_dict['x'][j_l:j_r].astype(int)
        y = events_dict['y'][j_l:j_r].astype(int)
        p = events_dict['p'][j_l:j_r]

        for c in range(2):
            mask = (p == c)
            pos = y[mask] * W + x[mask]
            count = np.bincount(pos, minlength=H*W)
            frames[i, c] = count.reshape(H, W)

    return frames

# Usage example
# events_dict = convert_events_to_dict(sample['events'])
# frames = integrate_events_to_frames(events_dict, frames_num=12)
# print(frames.shape)  # (12, 2, 260, 346)
```

## Data Acquisition
The device we use is the DAVIS346COLOR version. The camera related parameters are set as follows:
![](./SGED-device.png)
By designing the application scenario, we decided to adopt a dynamic posture that can convey emotions, which is convenient for recording dynamic event flow data. The output of our equipment depends on the software configured with the DAVIS346. Please refer to the following contents for the specific operation process of the software.

Official documentation: https://inivation.gitlab.io/dv/dv-docs/docs/getting-started.html

Or our records:
## Notes
* This data set can only be used for academic research and is strictly prohibited for commercial use!
* If this data set is used, please cite the following papers:
```bibtex
@inproceedings{wang2024fusion,
  title={Fusion of Heterogeneous Data for Enhanced Gesture Authentication: An RGB-Event Stream Approach},
  author={Wang, Binqiang and Lu, Lihua and Jiang, Jinzhe and Dong, Gang},
  booktitle={Chinese Conference on Biometric Recognition},
  pages={49--58},
  year={2024},
  organization={Springer}
}

@inproceedings{20230613559916 ,
language = {English},
copyright = {Compilation and indexing terms, Copyright 2023 Elsevier Inc.},
copyright = {Compendex},
title = {Spiking Emotions: Dynamic Vision Emotion Recognition Using Spiking Neural Networks},
journal = {CEUR Workshop Proceedings, International Conference on Algorithms, High Performance Computing and Artificial Intelligence, AHPCAI},
author = {Wang, Binqiang and Dong, Gang and Zhao, Yaqian and Li, Rengang and Yang, Hongbin and Yin, Wenfeng and Liang, Lingyan},
volume = {3331},
year = {2022},
pages = {50 - 58},
issn = {16130073},
address = {Virtual, Online, China},
}

@article{wang2023sged,
	title={SGED: A Benchmark dataset for Performance Evaluation of Spiking Gesture Emotion Recognition},
	author={Wang, Binqiang and Dong, Gang and Yaqian, Zhao and Rengang, Li and Lu, Cao and Lihua, Lu},
	journal={arXiv preprint arXiv:2304.14714},
	year={2023}
}
```
