# CAM-EEGNet: Channel Attention Module for µECoG Brain State Classification 

**Author**: Nele Felicitas Werner, 2025 (adapted 2026)

### Project Overview
This code is part of my Master's Thesis: 

**A Convolutional-based Deep Learning Model Detects Neural Modulations Following Chronic µECoG-based Cortical Stimulation** 

The goal of my thesis was to classify resting-state brain activity (pre- vs. post-stimulation) from micro-electrocorticographic (µECoG) recordings in a preclinical sheep model, in order to detect neural changes induced by cortical stimulation.
The following code contains a Channel Attention Module (CAM) integrated into EEGNet (Lawhern et al., 2018), a convolutional neural network designed for EEG/ECoG classification. The CAM uses scaled dot-product attention to focus on the most relevant channels, then passes the weighted signal into EEGNet for binary brain state classification.

---
**My Contribution**: I designed and implemented a Channel Attention Module (CAM) based on the description of Liu and Cai (2024) to handle variability in working electrodes across animals and integrated it into EEGNet (Lawhern et al., 2018) for brain state classification. 

---
## Problem
The data set consists of recordings from multiple animals for which the number and location of working electrodes differed. To enable model training across animals, missing channels were interpolated by duplicating the nearest adjacent channel to get a 24-channel data set according to the original electrode grid. (The interpolation is part of the preprocessing and not included in this code snippet)

However: 
- duplicated channels do not provide any additional information for the model
- not all channels contribute equally to classification, as some brain regions show stronger neural signals than others. 

**Solution**: A Channel Attention Module (CAM) is implemented that learns which channels are most informative and assigns them higher weights. 

### Model Architecture Overview: 
The CAM computes channel-wise relationships using scaled dot-product attention and applies higher weights to more informative channels. The weights of interpolated channels are set close to zero, to prevent an influence in the attention mechanism.

--- 
*Optional: The following section provides a more detailed description of the CAM and EEGNet architectures.*
### Detailed Description of CAM:
#### Input: 
Given the preprocessed µECoG data, the input $X_1$ has the following structure: $X_1  \in  \mathbb{R}^{B \times T \times C \times F}$ where: 
- B = 32 is the batch size
- T = 6000 are the time steps (6s, sampling rate 1000Hz)
- C = 24 is the number of channels
- F = 1 is the feature dimension

Additionally, a binary channel mask of shape (batch size, 24) indicates which chanels are working vs. interpolated.

#### Channel Attention Module (CAM)
The Channel Attention Module adapted from Liu and Cai (2024) addresses two challenges: 
1. Each animal has a different set of working electrodes.
2. Identifying more informative channels without a predefined ROI.

The CAM works as follows: 
1. **Feature Expansion**: First, the feature dimension is expaned to F=8 output features by applying a 1x1 convolution. This extends each channel's representation to 8 features, allowing the model to capture more patterns across channels.
2. **Reshaping**: After reshaping the data for the attention module, pairwise channel similarities are computed.
3. **Scaled Dot-Product Attention**: The similarity between channels is computed using a scaled dot product:

$$\text{Similarity}(p_i, p_j) = \frac{p_i \cdot p_j}{\sqrt{F \times T}}$$

Where: 
- $p_i \cdot p_j$ denotes the dot product between the feature vectors $p_i$ and $p_j$
- F is the number of features (8)
- T is the number of time steps (6000)
- $\sqrt{F \times T}$ is used to normalize the similarity score

The dot product measures similarity between channels: higher scores represent stronger functional relationships between two channels. To maintain similarity scores within a stable range, the dot products are scaled by dividing the values by the square root of the vector dimension $d_k = T \cdot F$, following the approach introduced in the Transformer architecture (Vaswani et al., 2023). This normalization prevents the values from becoming extremely large, which could lead to instability during training. 

4. **Channel Masking**: To prevent duplicated channels from influencing the attention mechanism, a binary mask is applied, setting the attention scores of duplicates to a very low value (e.g., -1e5):


$$\text{attention}_{masked} = \text{attention} + \begin{cases} 
0 & \text{if channel is working} \\
-1e5 & \text{if channel is interpolated}
\end{cases}$$

This ensures that after the attention scores are passed through a softmax function, which outputs weights between 0 and 1, large negative values result in weights close to zero. 

5. **Weighted Representation**: These weights form a matrix that is multiplied with the input µECoG signal to generate a weighted channel representation.
   
6. **Residual Connection**: To preserve the original input signal information, the weighted signal is then added to the raw input signal.

In summary, the CAM helps the model to focus on relevant, non-duplicated channels by assigning them higher weights. 


<img width="1860" height="537" alt="CAM_illustration" src="https://github.com/user-attachments/assets/6fc5d60b-97cf-4ff1-a88d-112f2e474e46" />
Figure 1. Overview of the Channel Attention Module.

### EEGNet 

After the Channel Attention Module, the standard EEGNet architecture (Lawhern et al., 2018) is used for classification. EEGNet is a convolutional neural network specifically designed fo Brain Computer Interface (BCI) applications using EEG (or µECoG). 

The architecture comprises a series of convolutional and pooling layers that use three types of convolutional operations: Conv2D, Depthwise Conv2D, and Separable Conv2D. 


1. **Conv2D (Temporal Convolution)**: Starting with Conv2D, which convolves the ECoG signal along the time axis, temporal features are extracted. The resulting feature map, containing band-pass filtered-like ECoG signals, is then processed by a Depthwise Conv2D.

2. **Depthwise Conv2D (Spatial Filtering)**: This uses convolutions along the spatial dimension to learn spatial filters over the input channels.

3. **Separable Conv2D**: This layer consists of a Depthwise Conv2D followed by a point-wise convolution. In the first step, the Depthwise Conv2D performs individual convolutions on each input channel, enabling the network to extract spatial features. In the second step, the pointwise convolution learns to combine these feature maps across channels. The Separable Conv2D reduces the number of model parameters, thereby improving computational efficiency.

Pooling layers, dropout, and batch normalization follow each step to stabilize the training process and reduce overfitting.

EEGNet's architecture captures both temporal and spatial patterns across brain regions. For a detailed description of the model architecture, see Lawhern et al. (2018).

<img width="3288" height="1216" alt="EEGNet" src="https://github.com/user-attachments/assets/de4355e5-22b8-4fa2-9946-596e80881c5c" />

Figure 2. Overview of EEGNet

---

### What Was Removed 
The following parts were removed from the original code in my thesis, to make the code more readable:
- training loops for different datasets
- full data pipeline and preprocessing functions
- GPU configuration and performance evaluation code
- Batch generator function

The submitted code focuses on the Channel Attention Module and its integration with EEGNet.

---
### References

Lawhern, V.J., Solon, A.J.,Waytowich, N.R., Gordon, S.M., Hung, C.P., Lance,
B.J., 2018. Eegnet: a compact convolutional neural network for eeg-based
brain–computer interfaces. Journal of Neural Engineering 15, 056013.
doi:10.1088/1741-2552/aace8c

Liu, B., Cai, Z., 2024. Based on channel and time attention convolutional network
for motor imagery electroencephalogram decoding, in: Proceedings
of the 2024 International Conference on Generative Artificial Intelligence
and Information Security, Association for Computing Machinery, New York,
NY, USA. pp. 223–228. doi:10.1145/3665348.3665387.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A.N.,
Kaiser, L., Polosukhin, I., 2023. Attention Is All You Need. doi:10.48550/
arXiv.1706.03762

