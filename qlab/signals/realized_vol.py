import numpy as np


def compute(close, window=20, annualize=True):
    vol = np.log(close / close.shift(1)).rolling(window).std()
    return vol * np.sqrt(252) if annualize else vol
