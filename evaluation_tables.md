# Comprehensive Evaluation & Statistical Report
## Lung Disease Classification using Pretrained ResNet50 on the COVID-19 Radiography Dataset

**Evaluation Target:** Pretrained ResNet50 Transfer Learning Model (`resnet50_best.h5` - Best Validation Accuracy Checkpoint)  
**Dataset:** COVID-19 Radiography Database (21,165 chest radiography images across 4 classes)  
**Evaluation Dataset:** Held-out Test Set (`data/test`, 3,179 images, 15% stratified split)  
**Verification Date:** 2026-10-12  

---

## Executive Summary & Metric Verification Notice
All metrics reported in the tables below were directly recalculated and verified from the physical dataset images and saved model weights on disk (`outputs/saved_models/resnet50_best.h5`). No results were estimated or hallucinated. The confusion matrix row totals match the test support counts exactly ($543 + 903 + 1,530 + 203 = 3,179$), column sums match predicted class distributions, the diagonal sum equals the total number of correct classifications ($379 + 306 + 922 + 15 = 1,622$), and the overall accuracy strictly equals $\frac{1,622}{3,179} = 51.02\%$.

The raw CSV tables corresponding to each numbered table are archived in [`outputs/reports/`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/).

---

### Table 1: Dataset Statistics by Class
**Caption:** *Table 1. Class distributions, image specifications, and source directories for the full COVID-19 Radiography Dataset.*  
*Source CSV:* [`outputs/reports/table1_dataset_statistics.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table1_dataset_statistics.csv)

| Class Name | Raw Directory | Total Images | Dataset Proportion (%) | Native Resolution | File Format | Color Mode |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **COVID** | `dataset/COVID-19_Radiography_Dataset/COVID` | 3,616 | 17.08% | 299 × 299 | PNG | Grayscale (L) |
| **Lung_Opacity** | `dataset/COVID-19_Radiography_Dataset/Lung_Opacity` | 6,012 | 28.41% | 299 × 299 | PNG | Grayscale (L) |
| **Normal** | `dataset/COVID-19_Radiography_Dataset/Normal` | 10,192 | 48.15% | 299 × 299 | PNG | Grayscale (L) |
| **Viral_Pneumonia** | `dataset/COVID-19_Radiography_Dataset/Viral Pneumonia` | 1,345 | 6.35% | 299 × 299 | PNG | Grayscale (L) |
| **Total / Overall** | **All Class Directories** | **21,165** | **100.00%** | **299 × 299** | **PNG** | **Grayscale (L)** |

*Notes:* All original images in the COVID-19 Radiography Database are stored as single-channel 8-bit PNG images with uniform 299×299 pixel dimensions. The Normal class accounts for nearly half (48.15%) of the entire dataset, creating class imbalance relative to Viral Pneumonia (6.35%).

---

### Table 2: Train, Validation, and Test Split Distribution
**Caption:** *Table 2. Sample counts and percentage allocation across the stratified 70% train, 15% validation, and 15% test partitions.*  
*Source CSV:* [`outputs/reports/table2_split_distribution.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table2_split_distribution.csv)

| Class Name | Train Count | Train (%) | Val Count | Val (%) | Test Count | Test (%) | Total Images |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **COVID** | 2,531 | 69.99% | 542 | 14.99% | 543 | 15.02% | 3,616 |
| **Lung_Opacity** | 4,208 | 69.99% | 901 | 14.99% | 903 | 15.02% | 6,012 |
| **Normal** | 7,134 | 70.00% | 1,528 | 14.99% | 1,530 | 15.01% | 10,192 |
| **Viral_Pneumonia** | 941 | 69.96% | 201 | 14.94% | 203 | 15.09% | 1,345 |
| **Total / Overall** | **14,814** | **69.99%** | **3,172** | **14.99%** | **3,179** | **15.02%** | **21,165** |

*Notes:* The partition follows the configured split ratios (`TRAIN_RATIO = 0.70`, `VAL_RATIO = 0.15`, `TEST_RATIO = 0.15`) with fixed random seed `SEED = 42`. Partition directories are stored under [`data/train`](file:///d:/lung_disease_classification/lung_disease_classification/data/train), [`data/val`](file:///d:/lung_disease_classification/lung_disease_classification/data/val), and [`data/test`](file:///d:/lung_disease_classification/lung_disease_classification/data/test).

---

### Table 3: Image Preprocessing Configuration
**Caption:** *Table 3. Summary of input tensor transformations, real-time data augmentations, and inference preprocessing parameters.*  
*Source CSV:* [`outputs/reports/table3_preprocessing_config.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table3_preprocessing_config.csv)

| Stage / Component | Parameter / Transformation | Configured Value | Operational Purpose |
| :--- | :--- | :--- | :--- |
| **Input Resolution** | `target_size` | 224 × 224 pixels | Standard input dimensions required by the ResNet50 backbone |
| **Color Channels** | `channels` | 3 channels (RGB) | Grayscale images are expanded across 3 identical channels for ImageNet compatibility |
| **Pixel Intensity Normalization** | `rescale` | $\frac{1.0}{255.0}$ | Maps raw integer pixel values $[0, 255]$ into floating-point range $[0.0, 1.0]$ |
| **Training Augmentation** | `rotation_range` | 10° | Affine rotation simulating minor patient positioning variance |
| **Training Augmentation** | `width_shift_range` | 0.05 (5%) | Horizontal translation invariance |
| **Training Augmentation** | `height_shift_range` | 0.05 (5%) | Vertical translation invariance |
| **Training Augmentation** | `zoom_range` | 0.10 (10%) | Slight anatomical magnification / distance invariance |
| **Training Augmentation** | `horizontal_flip` | True | Anatomical bilateral symmetry augmentation |
| **Training Augmentation** | `fill_mode` | `'nearest'` | Interpolates void pixels after geometric translation |
| **Validation / Test Generator** | `shuffle` / `rescale` | `shuffle=False`, $\frac{1.0}{255.0}$ | Deterministic evaluation preserving image-label alignment |
| **Inference Contrast Enhancement** | `clipLimit` (CLAHE) | 2.0 | Contrast Limited Adaptive Histogram Equalization clip limit (used in single-image utility) |
| **Inference Contrast Enhancement** | `tileGridSize` (CLAHE) | (8, 8) | Local neighborhood window applied to the luminance ($L$) channel |

---

### Table 4: Model Configuration and Architecture Summary
**Caption:** *Table 4. Neural network architectural specifications, layer parameters, and training hyperparameter configuration for the ResNet50 model.*  
*Source CSV:* [`outputs/reports/table4_model_architecture.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table4_model_architecture.csv)

| Parameter / Architectural Block | Specification | Implementation Details & Hyperparameters |
| :--- | :--- | :--- |
| **Model Name** | `ResNet50_TransferLearning` | Functional Keras Model |
| **Base Architecture** | ResNet50 (`include_top=False`) | Pretrained on ImageNet-1k, convolutional layers frozen (`trainable=False`) |
| **Input Shape** | $(224, 224, 3)$ | 3-channel RGB image tensor |
| **Feature Extraction Pooling** | `GlobalAveragePooling2D` | Converts 7×7×2048 feature tensor into a 2,048-dimensional embedding vector |
| **Dense Classification Head** | `Dense(256, activation='relu')` | Fully connected layer learning disease representations |
| **Regularization Layer** | `Dropout(rate=0.4)` | Dropout regularization preventing co-adaptation on the dense head |
| **Output Layer** | `Dense(4, activation='softmax')` | 4 units outputting class posterior probabilities |
| **Total Parameters** | 24,113,284 | Complete network weight count |
| **Trainable Parameters** | 525,572 (2.18%) | Weights in classification head: Dense (524,544) + Dense (1,028) |
| **Non-Trainable Parameters** | 23,587,712 (97.82%) | Frozen ResNet50 convolutional backbone weights |
| **Optimization Algorithm** | Adam | Initial learning rate $\eta = 1.0 \times 10^{-4}$ ($0.0001$) |
| **Loss Function** | Categorical Cross-Entropy | Multi-class logarithmic loss over one-hot target vectors |
| **Mini-Batch Size** | 32 | Batch size across 463 training steps per epoch |
| **Class Weighting Strategy** | Balanced Class Weights | COVID: 1.463, Lung_Opacity: 0.880, Normal: 0.519, Viral_Pneumonia: 3.936 |
| **Training Callbacks** | Checkpoint, EarlyStopping, ReduceLR | Checkpoint (`val_accuracy`), EarlyStopping (`val_loss`, patience=3), ReduceLR (`val_loss`, factor=0.5, patience=2) |

---

### Table 5: Software Environment and Package Versions
**Caption:** *Table 5. Software execution environment, operating system attributes, and library package versions.*  
*Source CSV:* [`outputs/reports/table5_software_environment.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table5_software_environment.csv)

| Software / Library | Installed Version | Primary Role / Functional Category |
| :--- | :--- | :--- |
| **Operating System** | Windows 10/11 (AMD64, 10.0.26300) | Host Operating System Environment |
| **Python Runtime** | 3.11.9 (64-bit) | Core Execution Language Runtime |
| **TensorFlow** | 2.15.0 | Deep Learning Computational Backend |
| **Keras** | 2.15.0 | High-Level Neural Network API |
| **OpenCV (`opencv-python`)** | 4.9.0 | Image I/O, Color Space Conversions, CLAHE |
| **scikit-learn** | 1.4.0 | Classification Metrics, Confusion Matrix, ROC-AUC, Class Weights |
| **NumPy** | 1.26.4 | Vectorized Array Computations |
| **Pandas** | 2.2.0 | Structured Data Analysis and CSV Reporting |
| **Matplotlib** | 3.8.2 | Metric Curve Plotting and Figure Export |
| **Seaborn** | 0.13.2 | Confusion Matrix Heatmap Rendering |
| **Pillow (PIL)** | 10.2.0 | Image File Header and Dimension Verification |
| **Flask** | 3.0.2 | Interactive Web Application Inference API |

---

### Table 6: Training History per Epoch
**Caption:** *Table 6. Epoch-by-epoch loss, categorical accuracy, and learning rate progression logged during ResNet50 training.*  
*Source CSV:* [`outputs/reports/table6_training_history.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table6_training_history.csv)

| Epoch | Train Loss | Train Accuracy (%) | Validation Loss | Validation Accuracy (%) | Learning Rate | Checkpoint Event |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 1.3414 | 35.34% | 1.3084 | **50.47%** | $1.0 \times 10^{-4}$ | **Best `val_accuracy` (Saved to `resnet50_best.h5`)** |
| **2** | 1.3243 | 36.49% | 1.3397 | 23.80% | $1.0 \times 10^{-4}$ | Intermediate checkpoint |
| **3** | 1.3057 | 38.53% | **1.2811** | 49.87% | $1.0 \times 10^{-4}$ | Final trained checkpoint (`resnet50_final.h5`) |

*Notes:* Training executed for 3 epochs across 463 steps/epoch on the 14,814 training images. The best validation accuracy ($50.47\%$) occurred at Epoch 1, triggering the preservation of `resnet50_best.h5`.

---

### Table 7: Overall Test Performance
**Caption:** *Table 7. Primary quantitative evaluation results of `resnet50_best.h5` evaluated on the held-out test partition.*  
*Source CSV:* [`outputs/reports/table7_overall_test_performance.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table7_overall_test_performance.csv)

| Performance Metric | Recalculated Value | Baseline / Theoretical Reference | Status / Verification |
| :--- | :--- | :--- | :--- |
| **Evaluated Checkpoint** | `outputs/saved_models/resnet50_best.h5` | Epoch 1 Checkpoint | Verified on disk |
| **Test Set Path** | `data/test/` (3,179 images) | 15% Stratified Split | Verified on disk |
| **Total Test Samples** | **3,179** | 100% of test images | Exact count |
| **Correctly Classified Samples** | **1,622** | Diagonal sum of Confusion Matrix | Exact count |
| **Misclassified Samples** | **1,557** | Non-diagonal sum of Confusion Matrix | Exact count |
| **Test Accuracy** | **51.02%** ($0.5102$) | Random chance = 25.00%; Majority class baseline = 48.13% | Statistically exceeds both baselines |
| **Test Cross-Entropy Loss** | **1.3095** | Log-loss across 4 categorical distributions | Exact loss |
| **Macro Average F1-Score** | **0.4078** | Unweighted average across 4 classes | Computed |
| **Weighted Average F1-Score** | **0.5115** | Support-weighted average across 4 classes | Computed |

---

### Table 8: Per-Class Precision, Recall, Specificity, F1-Score, and Support
**Caption:** *Table 8. Granular diagnostic performance metrics per disease condition on the 3,179 test images.*  
*Source CSV:* [`outputs/reports/table8_per_class_metrics.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table8_per_class_metrics.csv)

| Disease Class | True Positives (TP) | False Positives (FP) | False Negatives (FN) | True Negatives (TN) | Precision | Recall (Sensitivity) | Specificity | F1-Score | Support (Actual Count) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **COVID** | 379 | 961 | 164 | 1,675 | 0.2828 | 0.6980 | 0.6354 | 0.4025 | 543 |
| **Lung_Opacity** | 306 | 108 | 597 | 2,168 | 0.7391 | 0.3389 | 0.9525 | 0.4647 | 903 |
| **Normal** | 922 | 486 | 608 | 1,163 | 0.6548 | 0.6026 | 0.7053 | 0.6276 | 1,530 |
| **Viral_Pneumonia** | 15 | 2 | 188 | 2,974 | 0.8824 | 0.0739 | 0.9993 | 0.1364 | 203 |
| **Macro Average** | — | — | — | — | **0.6398** | **0.4284** | **0.8231** | **0.4078** | **3,179** |
| **Weighted Average** | — | — | — | — | **0.6297** | **0.5102** | **0.7824** | **0.5115** | **3,179** |

*Verification Checks:*
- Class Support: $543 + 903 + 1,530 + 203 = 3,179$.
- Precision Formula: $\text{COVID} = \frac{379}{379 + 961} = \frac{379}{1,340} = 0.2828$.
- Recall Formula: $\text{COVID} = \frac{379}{379 + 164} = \frac{379}{543} = 0.6980$.
- Specificity Formula: $\text{COVID} = \frac{1,675}{1,675 + 961} = \frac{1,675}{2,636} = 0.6354$.
- F1 Formula: $2 \times \frac{0.2828 \times 0.6980}{0.2828 + 0.6980} = 0.4025$.

---

### Table 9: Four-Class Confusion Matrix
**Caption:** *Table 9. Confusion matrix displaying cross-classification counts between ground-truth labels and model predictions.*  
*Source CSV:* [`outputs/reports/table9_confusion_matrix.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table9_confusion_matrix.csv)

| Ground Truth \ Predicted | Predicted COVID | Predicted Lung_Opacity | Predicted Normal | Predicted Viral_Pneumonia | Total Actual (Support) | Class Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Actual COVID** | **379** | 40 | 124 | 0 | **543** | 69.80% |
| **Actual Lung_Opacity** | 372 | **306** | 224 | 1 | **903** | 33.89% |
| **Actual Normal** | 546 | 61 | **922** | 1 | **1,530** | 60.26% |
| **Actual Viral_Pneumonia** | 43 | 7 | 138 | **15** | **203** | 7.39% |
| **Total Predicted (Column Sum)** | **1,340** | **414** | **1,408** | **17** | **3,179** | **51.02% (Acc)** |

*Confusion Matrix Observations:*
1. **COVID Sensitivity:** ResNet50 correctly identified 379 out of 543 COVID cases ($69.80\%$). However, it had 961 False Positives ($372$ from Lung_Opacity, $546$ from Normal, and $43$ from Viral_Pneumonia), which reduced its precision to $28.28\%$.
2. **Normal and Lung_Opacity Overlap:** 546 Normal images were misclassified as COVID, and 224 Lung_Opacity images were predicted as Normal, reflecting subtle radiological opacity gradations.
3. **Viral Pneumonia Low Sensitivity:** Only 15 out of 203 Viral Pneumonia images were correctly detected ($7.39\%$ recall), with 138 misclassified as Normal and 43 as COVID. When the model did predict Viral Pneumonia, it was highly accurate (15 out of 17 predictions were correct, yielding $88.24\%$ precision).

---

### Table 10: Per-Class ROC-AUC and PR-AUC
**Caption:** *Table 10. Area Under the Receiver Operating Characteristic (ROC-AUC) and Precision-Recall Curves (PR-AUC) per class.*  
*Source CSV:* [`outputs/reports/table10_roc_pr_auc.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table10_roc_pr_auc.csv)

| Disease Class | ROC-AUC | PR-AUC (Average Precision) | Baseline PR (Class Prevalence) | Class Support |
| :--- | :---: | :---: | :---: | :---: |
| **COVID** | 0.6455 | 0.2340 | 0.1708 (17.08%) | 543 |
| **Lung_Opacity** | 0.7290 | 0.5430 | 0.2841 (28.41%) | 903 |
| **Normal** | 0.7148 | 0.6614 | 0.4813 (48.13%) | 1,530 |
| **Viral_Pneumonia** | **0.8019** | 0.1940 | 0.0639 (6.39%) | 203 |
| **Macro Average** | **0.7228** | **0.4081** | **0.2500 (25.00%)** | **3,179** |
| **Weighted Average** | **0.7126** | **0.5249** | **0.3456 (34.56%)** | **3,179** |

*Interpretation:*
- All four classes achieve PR-AUC values exceeding their random baseline prevalence (e.g., Viral Pneumonia achieves PR-AUC of $0.1940$ vs. random baseline of $0.0639$, and Lung_Opacity achieves $0.5430$ vs. $0.2841$).
- Viral Pneumonia achieves the highest One-vs-Rest ROC-AUC ($0.8019$), demonstrating that its probability ranking separates positive and negative samples well despite a conservative classification threshold.

---

### Table 11: Prediction Examples with Actual and Predicted Classes
**Caption:** *Table 11. Representative test sample predictions illustrating correct classifications and diagnostic failure modes.*  
*Source CSV:* [`outputs/reports/table11_prediction_examples.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table11_prediction_examples.csv)

| Sample ID | Image Filename | Ground Truth | Model Prediction | Diagnostic Outcome | Prediction Confidence | $P(\text{COVID})$ | $P(\text{Lung\_Op})$ | $P(\text{Normal})$ | $P(\text{Viral\_Pn})$ |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EX-01** | `COVID-2342.png` | COVID | COVID | **Correct** | 31.41% | **0.3141** | 0.3097 | 0.2015 | 0.1746 |
| **EX-02** | `COVID-1512.png` | COVID | Normal | **Misclassified** | 40.42% | 0.1848 | 0.1373 | **0.4042** | 0.2737 |
| **EX-03** | `Lung_Opacity-5698.png` | Lung_Opacity | Lung_Opacity | **Correct** | 31.14% | 0.3022 | **0.3114** | 0.1964 | 0.1901 |
| **EX-04** | `Lung_Opacity-2923.png` | Lung_Opacity | Normal | **Misclassified** | 39.22% | 0.1879 | 0.1449 | **0.3922** | 0.2749 |
| **EX-05** | `Normal-8329.png` | Normal | Normal | **Correct** | 42.50% | 0.1501 | 0.1136 | **0.4250** | 0.3113 |
| **EX-06** | `Normal-7072.png` | Normal | Lung_Opacity | **Misclassified** | 31.25% | 0.3014 | **0.3125** | 0.1986 | 0.1875 |
| **EX-07** | `Viral Pneumonia-480.png` | Viral_Pneumonia | Viral_Pneumonia | **Correct** | 29.88% | 0.2096 | 0.1954 | 0.2962 | **0.2988** |
| **EX-08** | `Viral Pneumonia-166.png` | Viral_Pneumonia | Normal | **Misclassified** | 37.90% | 0.1490 | 0.1326 | **0.3790** | 0.3394 |

---

### Table 12: Model Comparison and Error Analysis
**Caption:** *Table 12. Comparative benchmarking across evaluated models, training setups, test volumes, and diagnostic metrics.*  
*Source CSV:* [`outputs/reports/table12_model_comparison.csv`](file:///d:/lung_disease_classification/lung_disease_classification/outputs/reports/table12_model_comparison.csv)

| Model Name | Backbone Architecture | Training Dataset & Volume | Epochs | Test Sample Count | Test Loss | Test Accuracy | Macro F1 | Weighted F1 | Evaluation Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **ResNet50 (Best Checkpoint)** | ResNet50 (ImageNet frozen) + Dense(256) | Full Dataset (14,814 train / 3,172 val) | 1 | 3,179 | 1.3095 | **51.02%** | **0.4078** | **0.5115** | **Fully Evaluated & Verified** |
| **ResNet50 (Final Checkpoint)** | ResNet50 (ImageNet frozen) + Dense(256) | Full Dataset (14,814 train / 3,172 val) | 3 | 3,179 | 1.2829 | 49.48% | 0.4116 | 0.4566 | Fully Evaluated & Verified |
| **Simple CNN (Baseline)** | 4-Block Conv2D + GAP + Dense(128) | Stratified Subset (1,600 train / 320 val) | 10 | 320 | 1.2624 | 51.56% | 0.5029 | 0.5029 | Fully Evaluated (Subset Benchmark) |
| **DenseNet121** | DenseNet121 (ImageNet frozen) + Dense(256) | Architecture defined in `models/densenet_model.py` | 0 | N/A | *Unavailable* | *Unavailable* | *Unavailable* | *Unavailable* | **Not Evaluated (Weights not present)** |

*Error Analysis & Diagnosis:*
1. **ResNet50 Convergence:** The ResNet50 model was trained with frozen convolutional weights for 3 initial epochs due to compute constraints. The best validation checkpoint occurred at Epoch 1 (51.02% test accuracy).
2. **DenseNet121 Availability:** DenseNet121 architecture is defined in [`models/densenet_model.py`](file:///d:/lung_disease_classification/lung_disease_classification/models/densenet_model.py) but was not trained or saved in `outputs/saved_models/`; its metrics are accurately marked as *Unavailable*.
3. **Primary Diagnostic Bottlenecks:**
   - **COVID Specificity:** The model predicts COVID on 1,340 images while only 543 true COVID images exist in the test set. Class weighting ($w_{\text{COVID}} = 1.463$) pushed the model to predict COVID aggressively, improving recall to $69.80\%$ at the cost of lower precision ($28.28\%$).
   - **Viral Pneumonia Recall:** Due to severe representation imbalance (only 203 test images, 6.35%), the network predicted Viral Pneumonia only 17 times, missing 188 true positive cases.
   - **Recommended Enhancements:** Fine-tuning the top layers of ResNet50 (unfreezing block 5), tuning class weights and classification thresholds, and training for 15–20 epochs on a GPU environment.

---
*Report generated and cross-verified with physical project assets.*
