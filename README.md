# Pedestrian Detection System

**Author:** Ernest Henry  
**GitHub:** github.com/ernesthenry

<img title="Pedestrian Detection Demo" src="gifs/1.gif" width="400" /> <img title="Pedestrian Detection Demo" src="gifs/2.gif" width="400"/>
<img title="Pedestrian Detection Demo" src="gifs/3.gif" width="400"/> <img title="Pedestrian Detection Demo" src="gifs/4.gif" width="400"/>

This pedestrian detection system is built on MMDetection framework and focuses on advancing research in pedestrian detection. It provides a comprehensive collection of both general-purpose and pedestrian-specific detectors for training and testing, along with pre-trained models and benchmarking capabilities across multiple pedestrian detection datasets.

## Key Features

* **Multiple Detection Models**: Support for various state-of-the-art detectors
* **Pre-trained Models**: Ready-to-use models for different datasets
* **Comprehensive Benchmarking**: Performance evaluation across standard datasets
* **Dataset Processing**: Tools and scripts for annotation processing
* **Real-time Inference**: Efficient detection for video streams

## Supported Detectors

Currently supported detector configurations with different backbones:

* **Cascade Mask R-CNN** - Multi-stage detection with instance segmentation
* **Faster R-CNN** - Two-stage object detection
* **RetinaNet** - Single-stage detector with focal loss
* **RetinaNet with Guided Anchoring** - Enhanced anchor generation
* **Hybrid Task Cascade (HTC)** - Multi-task learning approach
* **MGAN** - Multi-scale guided attention network
* **CSP** - Center and scale prediction network
* **F2DNet** - Feature fusion detection network

## Supported Datasets

* **[Caltech Pedestrian Dataset](http://www.vision.caltech.edu/Image_Datasets/CaltechPedestrians/)** - Standard benchmark
* **[CityPersons](https://github.com/cvgroup-njust/CityPersons)** - Urban pedestrian detection
* **[EuroCity Persons](https://eurocity-dataset.tudelft.nl/)** - European city dataset
* **[CrowdHuman](https://www.crowdhuman.org/)** - Dense crowd scenarios
* **[WiderPedestrian Challenge](https://competitions.codalab.org/competitions/20132)** - Large-scale detection

## Installation

### Prerequisites
- Python 3.7+
- PyTorch 1.6+
- CUDA 10.1+
- MMDetection dependencies

### Setup Instructions

1. **Clone the Repository**
```bash
git clone https://github.com/ernesthenry/pedestrian-detection.git
cd pedestrian-detection
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Install MMDetection**
```bash
pip install mmdet
```

For detailed installation instructions including Docker setup, refer to [INSTALL.md](INSTALL.md).

## Performance Benchmarks

### Pedestrian Detection Results (Autonomous Driving Datasets)

| Detector | Dataset | Backbone | Reasonable (%) | Heavy (%) |
|----------|---------|----------|----------------|-----------|
| Cascade Mask R-CNN | CityPersons | HRNet | 7.5 | 28.0 |
| Cascade Mask R-CNN | CityPersons | MobileNet | 10.2 | 37.3 |
| Faster R-CNN | CityPersons | HRNet | 10.2 | 36.2 |
| RetinaNet | CityPersons | ResNeXt | 14.6 | 39.5 |
| HTC | CityPersons | ResNeXt | 9.5 | 35.8 |
| MGAN | CityPersons | VGG | 11.2 | 52.5 |
| CSP | CityPersons | ResNet-50 | 10.9 | 41.3 |
| Cascade Mask R-CNN | Caltech | HRNet | 1.7 | 25.7 |
| Cascade Mask R-CNN | EuroCity | HRNet | 4.4 | 21.3 |

### General Human Detection Results

| Detector | Dataset | Backbone | AP (%) |
|----------|---------|----------|--------|
| Cascade Mask R-CNN | CrowdHuman | HRNet | 84.1 |

## Getting Started

### Quick Demo

Run detection on sample images using a pre-trained model:

```bash
python tools/demo.py config checkpoint input_dir output_dir
```

Example with pre-trained CityPersons model:
```bash
python tools/demo.py configs/cityperson/cascade_hrnet.py ./models_pretrained/epoch_5.pth.stu demo/ result_demo/
```

### Training

**Single GPU Training:**
```bash
python tools/train.py configs/cityperson/cascade_hrnet.py
```

**Multi-GPU Training:**
```bash
./tools/dist_train.sh configs/cityperson/cascade_hrnet.py 4
```

### Testing and Evaluation

**CityPersons Evaluation:**
```bash
python ./tools/test_city_person.py configs/cityperson/cascade_hrnet.py ./models_pretrained/epoch_ 5 6 --out result_citypersons.json --mean_teacher
```

**EuroCity Persons Evaluation:**
```bash
python ./tools/test_euroCity.py configs/eurocity/cascade_hrnet.py ./models_pretrained/epoch_ 147 148 --mean_teacher
```

**Multi-GPU Testing:**
```bash
./tools/dist_test.sh configs/crowdhuman/cascade_hrnet.py ./models_pretrained/epoch_19.pth.stu 8 --out results.pkl --eval bbox
```

## Project Structure

```
pedestrian-detection/
├── configs/                 # Configuration files for different models
├── tools/                   # Training and testing scripts
├── models_pretrained/       # Pre-trained model weights
├── demo/                    # Sample images for testing
├── datasets/                # Dataset processing scripts
├── mmdet/                   # Core detection framework
├── docs/                    # Documentation
└── requirements.txt         # Python dependencies
```

## Dataset Preparation

For detailed dataset preparation instructions, refer to [Datasets-PreProcessing.md](Datasets-PreProcessing.md).

### Key Steps:
1. Download target datasets
2. Convert annotations to COCO format
3. Organize directory structure
4. Update configuration files

## Configuration Files

Each detector-dataset combination has its own configuration file located in the `configs/` directory:

- `configs/cityperson/` - CityPersons dataset configurations
- `configs/caltech/` - Caltech dataset configurations  
- `configs/eurocity/` - EuroCity Persons configurations
- `configs/crowdhuman/` - CrowdHuman configurations

## Advanced Features

### Model Architecture Components

**Backbone Networks:**
- HRNet (High-Resolution Network)
- ResNet/ResNeXt
- MobileNet (for mobile deployment)
- VGG (legacy support)

**Detection Heads:**
- RPN (Region Proposal Network)
- Multi-scale feature fusion
- Attention mechanisms
- Cascade refinement

### Training Strategies

**Data Augmentation:**
- Random horizontal flipping
- Multi-scale training
- Mixup and CutMix
- Mosaic augmentation

**Optimization:**
- Multi-step learning rate scheduling
- Warmup strategies
- Gradient clipping
- Mixed precision training

## Applications

This pedestrian detection system is designed for:

- **Autonomous Driving**: Vehicle safety systems
- **Surveillance Systems**: Security and monitoring
- **Smart Cities**: Traffic analysis and crowd management
- **Robotics**: Navigation and obstacle avoidance
- **Mobile Applications**: Real-time pedestrian detection

## Performance Optimization

### Inference Speed
- Model quantization for deployment
- TensorRT optimization
- ONNX model conversion
- Mobile-friendly architectures

### Accuracy Improvements
- Ensemble methods
- Test-time augmentation
- Model distillation
- Domain adaptation techniques

## Future Enhancements

- **Transformer Integration**: Vision transformer backbones
- **3D Detection**: Depth-aware pedestrian detection
- **Video Tracking**: Temporal consistency in detection
- **Edge Deployment**: Optimization for mobile devices
- **Multi-modal Fusion**: RGB + thermal/LiDAR integration

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes with appropriate tests
4. Submit a pull request with detailed description

## License

This project is licensed under the Apache 2.0 License - see the LICENSE file for details.