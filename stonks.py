import numpy as np
import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import joblib
import matplotlib.pyplot as plt
import yfinance as yf
import pickle as pkl

model=load_model('stock_model.h5')
scaler=joblib.load('scaler.pkl')
st.title('Stock Price Prediction using LSTM')
st.markdown('Predict future stock prices using Deep-Learning (LSTM)')
ticker=st.text_input('Enter stock symbol (E.g. AAPL, TSLA, or INFI.NS)', 'AAPL')
if st.button('predict'):
    data=yf.download(ticker, start='2020-01-01', end='2025-10-01')
    st.write('Latest data:')
    st.dataframe(data.tail())

