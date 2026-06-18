import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LayerNormalization, MultiHeadAttention, Dropout, Flatten

def transformer_model(input_shape):
    inp = Input(shape=input_shape)

    attn = MultiHeadAttention(num_heads=4, key_dim=32)(inp, inp)
    attn = Dropout(0.1)(attn)
    x = LayerNormalization()(inp + attn)

    ff = Dense(64, activation='relu')(x)
    ff = Dense(input_shape[-1])(ff)

    x = LayerNormalization()(x + ff)

    x = Flatten()(x)
    out = Dense(1)(x)

    model = Model(inputs=inp, outputs=out)

    model.compile(optimizer='adam', loss='mse')

    return model