################################################################################
#                                                                              
#   CAM-EEGNet: Channel Attention Module and EEGNet for ECoG Brain State Classification               
#                                                                             
#   Master's Thesis - A Convolutional-based Deep Learning Model Detects Neural
#   Modulations Following Chronic μECoG-based Cortical Stimulation                  
#                                                                              
#   This code implements a Channel Attention Module (CAM) integrated   
#   with EEGNet (Lawhern et al. 2018) for ECoG-based binary classification of brain states
#   in a preclinical sheep model (pre- and post-stimulation neural activity). 
# 
#   The attention mechanism computes how similar each channel is to every 
#   other channel using a scaled dot-product.
#                                                                              
#   Input:  (batch, 6000, 24, 1) ECoG data + channel mask (batch, 24)         
#   Output: Binary classification (pre/post-stimulation resting state activity)                    
#                                                                              
#   Nele Felicitas Werner, 2025 (adapted 2026)                                                       
#                                                                                                                                        
################################################################################


######################################################
###                    Imports                    ####
######################################################

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Dense, Activation, Permute, SpatialDropout2D, Dropout, Conv2D, AveragePooling2D,
    SeparableConv2D, DepthwiseConv2D, BatchNormalization,
    Input, Flatten, Lambda, Add)
from tensorflow.keras.constraints import max_norm


######################################################
###         Channel Attention Module  (CAM)       ####
######################################################
class ChannelAttention(tf.keras.layers.Layer):
    '''
    Channel Attention Module for ECoG data.

    CAM learns channel-wise dependencies using a scaled dot-product attention mechanism.
    A 1×1 convolution is used to project each channel into a higher-dimensional feature space
    before computing attention weights. 
    '''
    def __init__(self, feature_dim=8, **kwargs):
        '''
        Initialize the Channel Attention layer.
    
        Creates a 1×1 convolution that projects each channel into a 
        higher-dimensional feature space for attention computation.
    
        Inputs:
        - feature_dim (int): Number of output filters for the 1×1 conv.
        '''
        super(ChannelAttention, self).__init__(**kwargs)
        # 1x1 convolution: channel feature expansion
        self.feature_dim = feature_dim
        self.conv_1x1 = tf.keras.layers.Conv2D(
            filters=feature_dim,
            kernel_size=(1, 1),
            padding='same',
            activation= None,
            kernel_initializer='he_normal'
        )

    def call(self, inputs, channel_mask):
        '''
        Forward pass of the Channel Attention layer.
        Inputs:
        - inputs: The input tensor of shape [B, C, T, 1] (batch size, channels, time steps, features).
        - channel_mask: A boolean mask of shape [B, C] indicating which channels are real (True) 
        or duplicated (False).

        Outputs:
        - output: The output tensor after applying channel attention.
        '''

        B = tf.shape(inputs)[0]
        C = tf.shape(inputs)[1]
        T = tf.shape(inputs)[2]
        
        # =========================================================
        # 1) FEATURE EXPANSION
        # =========================================================
        channel_features = self.conv_1x1(inputs) #[B, C, T, F]
        channel_features_flat = tf.reshape(
            channel_features, 
            [B, C, T * self.feature_dim]
        )
        
        # =========================================================
        # 2) SIMILARITY COMPUTATION (scaled dot-product)
        # =========================================================
        # compute dimension for scaling
        d = self.feature_dim * T

        # scale features to prevent large softmax values
        scaling_factor = tf.math.sqrt(tf.cast(d, tf.float32))
        features_scaled = channel_features_flat / scaling_factor

        # compute similarity: each channel compared to every other channel
        # result shape: [B, C, C]
        attention_scores = tf.matmul(
            features_scaled, 
            tf.transpose(features_scaled, perm=[0, 2, 1])
        )
        
        # =========================================================
        # 3) CHANNEL MASKING
        # =========================================================
        # convert boolean mask to float [B, C]
        channel_mask = tf.cast(channel_mask, tf.float32)

        # create pairwise mask: valid[i] AND valid[j] → [B, C, C]
        # only allow attention between two real channels
        valid_mask = tf.einsum('bi,bj->bij', channel_mask, channel_mask)

        # set invalid channel pairs to very negative value
        # this forces softmax to assign close to 0 probability to invalid pairs
        scores_masked = tf.where(
            valid_mask > 0,           # if both channels are valid: keep score
            attention_scores,        # otherwise: set to -1e5 (almost zero)
            tf.ones_like(attention_scores) * -1e5
        )

        # =========================================================
        # 4) NUMERICALLY STABLE SOFTMAX
        # =========================================================
        # subtract max value per row before applying exp() to prevent very large values
        scores_max = tf.reduce_max(scores_masked, axis=-1, keepdims=True)
        scores_shifted = scores_masked - scores_max

        # apply exponential (invalid channels stay 0)
        exp_scores = tf.exp(scores_shifted) * valid_mask

        # normalize to get attention weights
        sum_exp = tf.reduce_sum(exp_scores, axis=-1, keepdims=True) + 1e-8
        attn_weights = exp_scores / sum_exp

        # =========================================================
        # 5) WEIGHTED AGGREGATION
        # =========================================================
        # matrix multiplication: [B, C, C] x [B, C, F] --> [B, C, F]
        attended = tf.matmul(attn_weights, channel_features_flat)

        # reshape from flat [B, C, T*F] back to [B, C, T, F]
        output = tf.reshape(attended, [B, C, T, self.feature_dim])

        return output 

######################################################
###              CAM - EEGNet Model               ####
######################################################

def CAM_EEGNet(nb_classes=1, Chans=24, Samples=6000, 
               dropoutRate=0.25, kernLength=100, F1=8, 
               D=2, F2=16, norm_rate=0.25, dropoutType='Dropout'):
    '''
    EEGNet with integrated Channel Attention Module.
    '''
    if dropoutType == 'SpatialDropout2D':
        dropoutType = SpatialDropout2D
    elif dropoutType == 'Dropout':
        dropoutType = Dropout
    else:
        raise ValueError('dropoutType must be SpatialDropout2D or Dropout')
    
    input1 = Input(shape=(Samples, Chans, 1))
    
    # =========================================================
    # 1) CHANNEL ATTENTION MODULE (CAM)
    # =========================================================
    # channel mask input - indicates which channels are original vs duplicated
    channel_mask = Input(shape=(Chans,), dtype=tf.bool, name='channel_mask')
    
    # transpose from [B, T, C, 1] to [B, C, T, 1] for channel-wise attention
    input_transposed = Permute((2, 1, 3))(input1) # [B, C, T, 1]
    
    # apply channel attention while masking duplicated/missing channels
    cam_output = ChannelAttention(feature_dim=8)(input_transposed, channel_mask)
    
    # reshape back to EEGNet expected format
    cam_output = Lambda(lambda x: tf.transpose(x, perm=[0, 2, 1, 3]))(cam_output)
    cam_output = Conv2D(1, (1, 1), padding='same',
                        kernel_initializer='he_normal')(cam_output)
    
    # residual connection
    cam_output = Add()([input1, cam_output])
    
    # =========================================================
    # 2) EEGNet - Block 1: Temporal Convolution
    # =========================================================
    block1 = Conv2D(F1, (kernLength, 1), padding='same',
                    use_bias=False, kernel_initializer='he_uniform')(cam_output)
    block1 = BatchNormalization()(block1)
    
    # depthwise convolution (Spatial Filtering)
    block1 = DepthwiseConv2D((1, Chans), use_bias=False,
                            depth_multiplier=D,
                            depthwise_constraint=max_norm(1.))(block1)
    block1 = BatchNormalization()(block1)
    block1 = Activation('elu')(block1)
    block1 = AveragePooling2D((2,1))(block1)
    block1 = dropoutType(dropoutRate)(block1)
    
    # =========================================================
    # 3) EEGNet - Block 2: Separable Convolution
    # =========================================================
    block2 = SeparableConv2D(F2, (16,1),
                            use_bias=False, padding='same')(block1)
    block2 = BatchNormalization()(block2)
    block2 = Activation('elu')(block2)
    block2 = AveragePooling2D((4,1))(block2)
    block2 = dropoutType(dropoutRate)(block2)
        
    # =========================================================
    # 4) Classification
    # =========================================================
    flatten = Flatten(name='flatten')(block2)
    dense = Dense(nb_classes, name='dense',
                  kernel_constraint=max_norm(norm_rate))(flatten)
    
    output = Activation('sigmoid', name='sigmoid')(dense)
    
    return Model(inputs=[input1, channel_mask], outputs=output)


######################################################
###    Model Training - with random data          ####
######################################################

if __name__ == "__main__":
    # instantiate model
    model = CAM_EEGNet(nb_classes=1, Chans=24, Samples=6000)
    model.compile(optimizer="adam", loss="binary_crossentropy")

    # random input data
    X = np.random.randn(32, 6000, 24, 1).astype(np.float32)

    # simulated channel mask (False = missing/duplicated channels)
    mask = np.ones((32, 24), dtype=bool)
    mask[:, [1, 4, 13]] = False

    # random binary labels
    y = np.random.randint(0, 2, (32, 1)).astype(np.float32)

    # one training step (to check if it is working)
    loss = model.train_on_batch([X, mask], y)

    print(f"Model ran successfully. Loss: {loss:.4f}")
