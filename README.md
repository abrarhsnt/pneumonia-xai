# Interpretable Pneumonia Detection from Chest X-Rays

### Few-Shot ResSENet-50 with LIME and Grad-CAM++ for Clinically Interpretable Medical Imaging AI

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow)
![ResNet50](https://img.shields.io/badge/Architecture-ResNet--50-red)
![LIME](https://img.shields.io/badge/Explainability-LIME-purple)
![Grad-CAM++](https://img.shields.io/badge/Explainability-Grad--CAM%2B%2B-green)
![Medical Imaging](https://img.shields.io/badge/Domain-Medical%20Imaging-blue)

---

## Overview

Pneumonia remains a major cause of mortality worldwide, particularly in developing nations. Deep learning has demonstrated strong potential for detecting pneumonia from chest X-rays, but the **black-box nature** of deep neural networks remains a major barrier to clinical adoption.

This project addresses that challenge by developing a **high-performing and interpretable CNN-based pneumonia detection system**.

Rather than focusing solely on predictive accuracy, the project aims to make model decisions **transparent, explainable, and clinically interpretable** by combining:

* **ResNet-50** for deep visual feature extraction
* **Squeeze-and-Excitation (SE) attention blocks** for channel-wise feature recalibration
* **Few-Shot Learning (FSL)** for learning with limited labeled data
* **LIME** for local, region-wise explanations
* **Grad-CAM++** for gradient-based visual explanations
* **Hadamard-product fusion** to combine the complementary explanations

> **Goal:** Develop a pneumonia detection model whose predictions can be examined visually rather than treated as unexplained black-box outputs.

---

# Dataset

The project uses the **RSNA Pneumonia Detection Challenge** dataset.

| Metric                     |                               Value |
| -------------------------- | ----------------------------------: |
| **Source**                 |  RSNA Pneumonia Detection Challenge |
| **Total Images**           | 26,824 high-resolution chest X-rays |
| **Classes**                |           Pneumonia / Non-Pneumonia |
| **Training Images**        |                              21,459 |
| **Validation Images**      |                               5,365 |
| **Train/Validation Split** |                               80/20 |

The dataset presents common challenges in medical imaging, including limited labeled data and the need for models to generalize across diverse patient populations.

## Data Augmentation

Extensive augmentation was applied to improve robustness and reduce overfitting:

* Rescaling for normalization
* Random rotations up to **40°**
* Width and height shifts of **20%**
* Shearing of **20%**
* Zooming of **20%**
* Horizontal flipping
* Nearest-neighbor fill mode

---

# Methodology

## Workflow

The complete pipeline progresses from chest X-ray preprocessing through model training, evaluation, and explanation generation.

![Methodology](figures/METHODOLOGY.svg)

*Figure 1: Complete workflow of the pneumonia detection and interpretability pipeline - from data preprocessing through model training to explanation generation.*

---

# Model Architecture

## ResSENet-50

The proposed architecture is a **Few-Shot Learning-enabled ResNet-50 enhanced with Squeeze-and-Excitation (SE) attention blocks**.

![ResSENet-50 Architecture](figures/RESSENET50.svg)

*Figure 2: ResSENet-50 model architecture showing SE blocks integrated on top of a customized ResNet-50 backbone.*

### Architecture Components

| Component                         | Description                                            | Role                                        |
| --------------------------------- | ------------------------------------------------------ | ------------------------------------------- |
| **ResNet-50 Backbone**            | Pre-trained on ImageNet and fine-tuned on chest X-rays | Hierarchical feature extraction             |
| **Squeeze-and-Excitation Blocks** | Channel-wise attention mechanism                       | Recalibrates feature responses              |
| **Dropout (50%)**                 | Random neuron deactivation                             | Reduces overfitting                         |
| **Dense + Sigmoid**               | Binary classification output                           | Produces probability scores                 |
| **Few-Shot Learning (n=5)**       | Meta-learning with 5 samples per batch                 | Supports learning from limited labeled data |

### Why ResSENet-50?

**ResNet-50** provides strong hierarchical feature extraction through residual connections.

**SE blocks** dynamically recalibrate channel responses, allowing the network to emphasize features that are more relevant to pneumonia detection.

**Few-Shot Learning** provides a mechanism for learning effectively when labeled medical data is limited.

**Dropout regularization** helps the model generalize to unseen X-ray images.

---

# Squeeze-and-Excitation Attention

The SE component operates through two primary stages:

![Squeeze-and-Excitation Block](figures/SE.svg)

*Figure 3: Illustration of the SE block showing the "squeeze" stage (global average pooling) and "excitation" stage (channel recalibration).*

### 1. Squeeze

Global average pooling compresses spatial information into a single value per channel, capturing global contextual information.

### 2. Excitation

A fully connected network generates channel-specific weights that determine the relative importance of each feature channel.

This allows the network to **dynamically emphasize relevant visual features** during prediction.

---

# Explainable AI

A central focus of this project is addressing the **black-box problem in medical imaging AI**.

Two complementary interpretability methods were used:

### LIME

**Local Interpretable Model-Agnostic Explanations**

LIME:

* Perturbs the input image
* Observes how perturbations affect the prediction
* Fits a simple interpretable model around the prediction
* Identifies influential image regions
* Provides **local, region-wise perturbation stability**

### Grad-CAM++

**Gradient-weighted Class Activation Mapping++**

Grad-CAM++:

* Computes gradients of the model output with respect to feature maps
* Generates spatial heatmaps
* Identifies regions influencing the model's prediction
* Provides **gradient-based visual sensitivity**

---

# Explanation Fusion

Rather than relying on either method independently, their outputs are combined using an element-wise multiplication, or **Hadamard product**:

```text
C = H ⊙ L
```

where:

* `H` = Grad-CAM++ heatmap
* `L` = LIME explanation
* `C` = fused explanation

### Why Fuse LIME and Grad-CAM++?

The fusion provides three major benefits:

**Consensus Prioritization**

Grad-CAM++ intensity is retained primarily where LIME also identifies relevant regions.

**Noise Suppression**

Grad-CAM++ activations outside LIME-supported regions are suppressed.

**Complementary Synergy**

The approach combines gradient-based pathological sensitivity with anatomically coherent region-wise explanations.

![Explainability Pipeline](figures/EXPLAINABILITY.svg)

*Figure 4: Visual explanations showing (a) Original X-ray image, (b) Grad-CAM++ heatmap, (c) LIME explanation, and (d) Fused visualization combining both techniques.*

---

# Results

## Model Performance Comparison

| Model                       | Training Accuracy | Validation Accuracy |  AUC-ROC |
| --------------------------- | ----------------: | ------------------: | -------: |
| **FSL-enabled ResSENet-50** |             83.0% |           **84.0%** | **0.87** |
| ResNet-50 + SE              |             99.5% |               82.0% |        — |
| ResNet-50 Baseline          |             82.7% |               79.5% |        — |
| VGG19                       |             77.5% |               77.5% |        — |
| KAN                         |             91.7% |               61.9% |        — |

The proposed **FSL-enabled ResSENet-50** achieved the highest validation accuracy at **84.0%** and an **AUC-ROC of 0.87**.


---

## Detailed Performance Metrics

| Metric                   |     Value | Clinical Implication                      |
| ------------------------ | --------: | ----------------------------------------- |
| **Validation Accuracy**  | **84.0%** | Strong generalization to unseen data      |
| **Precision**            |  **0.75** | Lower false-positive rate                 |
| **Recall / Sensitivity** |  **0.37** | Limited detection of true pneumonia cases |
| **F1-Score**             |  **0.50** | Precision-recall trade-off                |
| **AUC-ROC**              |  **0.87** | Strong discriminative ability             |

![ROC Curve](figures/ROC.png)

*Figure 5: ROC curve showing the model's discriminative ability with AUC-ROC of 0.87, demonstrating strong performance in distinguishing pneumonia from non-pneumonia cases.*

### Key Performance Insight

The model demonstrates a notable **precision-recall trade-off**.

With a precision of **0.75**, the model produces relatively few false positives among its positive predictions. However, its recall of **0.37** indicates that a substantial number of actual pneumonia cases are not detected.

This highlights an important consideration for medical AI: **high overall accuracy or precision does not necessarily imply adequate screening sensitivity**.

---

# Interpretability Analysis

## LIME and Grad-CAM++ Visualizations

The explanation pipeline provides visual insight into the regions influencing model predictions.

![LIME Explanation](figures/LIME.svg)

*Figure 6: LIME explanation visualization - highlighting lung regions showing opacity and consolidation.*

![Grad-CAM++ Explanation](figures/GRAD-CAM++.svg)

*Figure 7: Grad-CAM++ explanation visualization - model focuses on expected anatomical structures (heart silhouette, diaphragm).*

### Observed Model Behavior

**Pneumonia Cases**

The model consistently focuses on lung regions associated with opacity, consolidation, or ground-glass opacities.

**Non-Pneumonia Cases**

The model focuses on expected anatomical structures such as the heart silhouette, diaphragm, and trachea.

**Clinical Alignment**

The highlighted regions provide evidence that the model is responding to visually meaningful areas associated with radiological assessment.

---

# Clinical Relevance

| Aspect                      | Observation                                     | Potential Value                                   |
| --------------------------- | ----------------------------------------------- | ------------------------------------------------- |
| **Feature Focus**           | Model attends to lung fields and hilar regions  | Aligns with radiological practice                 |
| **Pathology Detection**     | Highlights opacity and consolidation            | Indicates learning of disease-associated patterns |
| **False Positive Analysis** | Heatmaps reveal areas of model confusion        | Supports iterative model improvement              |
| **Trust Building**          | Visual explanations expose prediction rationale | Helps make AI decisions more interpretable        |

The interpretability pipeline is particularly useful for examining whether the model is focusing on clinically meaningful regions rather than irrelevant image artifacts.

---

# Business & Healthcare Impact

| Stakeholder              | Potential Value                                                                    |
| ------------------------ | ---------------------------------------------------------------------------------- |
| **Healthcare Providers** | Faster pneumonia screening and potentially earlier intervention                    |
| **Radiologists**         | Interpretable predictions that can support, rather than replace, expert assessment |
| **Patients**             | Greater transparency around AI-assisted predictions                                |
| **Public Health**        | Potentially scalable screening support in resource-limited settings                |

The project's broader objective is to demonstrate how interpretable AI could help bridge the gap between deep learning performance and clinical trust.

---

# Technical Skills Demonstrated

### Deep Learning

* CNN architecture design
* ResNet-50
* Transfer learning
* Few-Shot Learning
* Squeeze-and-Excitation attention
* Dropout regularization
* Binary image classification

### Medical Imaging

* Chest X-ray preprocessing
* Medical image augmentation
* Pneumonia classification
* Radiological feature analysis
* Model generalization

### Explainable AI

* LIME
* Grad-CAM++
* Explanation fusion
* Visual model interpretation
* Clinical alignment analysis

### Model Evaluation

* Accuracy
* Precision
* Recall / Sensitivity
* F1-score
* ROC-AUC
* Comparative benchmarking

---

# Technical Stack

| Technology                 | Purpose                      |
| -------------------------- | ---------------------------- |
| **Python**                 | Core programming language    |
| **TensorFlow / Keras**     | Deep learning framework      |
| **ResNet-50**              | CNN backbone                 |
| **Squeeze-and-Excitation** | Attention mechanism          |
| **LIME**                   | Local model interpretability |
| **Grad-CAM++**             | Gradient-based visualization |
| **NumPy / Pandas**         | Data processing              |
| **Matplotlib / Seaborn**   | Visualization                |
| **Adam Optimizer**         | Model optimization           |

---





---

# Reproducibility

Clone the repository and install the required dependencies:

```bash
git clone <YOUR-REPOSITORY-URL>
cd <YOUR-REPOSITORY-NAME>

pip install -r requirements.txt
```

The project contains the model implementation, preprocessing pipeline, evaluation workflow, and interpretability components required to reproduce the analysis.

---

# Limitations

Several limitations should be considered when interpreting the results:

* The validation recall of **0.37** indicates that many true pneumonia cases remain undetected.
* Medical imaging datasets may contain population and acquisition biases that affect generalization.
* Model explanations should be considered interpretability aids rather than proof of clinical reasoning.
* The system has not been established as a clinically validated diagnostic device.
* Further external validation would be required before considering deployment in real clinical environments.

Future work could focus on improving sensitivity, calibration, external validation, dataset diversity, and robustness to variations in imaging conditions.

---

# Future Directions

Potential areas for further development include:

* Improving pneumonia recall while maintaining acceptable precision
* External validation on independent hospital datasets
* Calibration of predicted probabilities
* More robust few-shot learning strategies
* Additional attention mechanisms
* Comparison with newer vision architectures
* Quantitative evaluation of explanation quality
* Radiologist-assisted validation of highlighted regions
* Robustness testing across different imaging sources

---

# References

1. Shih, G., et al. (2019). *Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia.* Radiology: Artificial Intelligence, 1, e180041.

2. Rajpurkar, P., et al. (2018). *Deep Learning for Chest Radiograph Diagnosis: A Retrospective Comparison of the CheXNeXt Algorithm to Practicing Radiologists.* PLOS Medicine, 15, e1002686.

3. Hu, J., et al. (2019). *Squeeze-and-Excitation Networks.* arXiv:1709.01507.

4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* arXiv:1602.04938.

5. Chattopadhay, A., et al. (2018). *Grad-CAM++: Generalized Gradient-Based Visual Explanations for Deep Convolutional Networks.* IEEE Winter Conference on Applications of Computer Vision.

6. Finn, C., Abbeel, P., & Levine, S. (2017). *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks.* arXiv:1703.03400.

---

# Disclaimer

> **Research / Educational Use Only**
>
> This project is intended for research and educational purposes. It is **not a clinically validated diagnostic tool** and should not be used to diagnose pneumonia, make treatment decisions, or replace professional medical judgment.

---

# Author

**Md Abrar Hasnat**

md.abrar.hasnat@g.bracu.ac.bd

---

