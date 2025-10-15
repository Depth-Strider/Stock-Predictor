import os
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

MODEL_DIR=Path('models')
MODEL_DIR.mkdir(exist_ok=True)
st.set_page_config(page_title='Stock Prise Predictor (LSTM)', layout='wide')
@st.cache_data
def download_data(ticker:str, start:str, end:str)->pd.DataFrame:
    df=yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError('No data downloaded, check ticker and dates')
    df=df[['Close']].rename(columns={'Close':'close'})
    df.index=pd.to_datetime(df.index)
    return df
def create_sequences(values:np.ndarray, seq_len:int):
    X, y=[], []
    for i in range(seq_len, len(values)):
        X.append(values[i-seq_len:i,0])
        y.append(values[i,0])
    X=np.array(X)
    y=np.array(y)
    return X.reshape((X.shape[0], X.shape[1], 1)), y
def build_lstm(seq_len:int, n_units:int=50, dropout:float=0.2):
    model=Sequential()
    model.add(LSTM(n_units, return_sequences=True, input_shape=(seq_len, 1)))
    model.add(Dropout(dropout))
    model.add(LSTM(n_units))
    model.add(Dropout(dropout))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model
def save_scaler(scaler, ticker):
    joblib.dump(scaler, MODEL_DIR/f'{ticker}_scaler.gz')
def load_scaler(ticker):
    path=MODEL_DIR/f'{ticker}_scaler.gz'
    if not path.exists():
        return None
    return joblib.load(path)
def save_keras_model(model, ticker):
    model.save(MODEL_DIR/f'{ticker}_lstm.h5')
def load_keras_model(ticker):
    path=MODEL_DIR/f'{ticker}_lstm.h5'
    if not path.exists():
        return None
    return load_model(path)

st.title('Stock Price Prediction (LSTM)')
st.markdown('Train LSTM on historical prices from Yahoo Finance, predict future prices')
col1, col2=st.columns([1,1])
with col1:
    ticker=st.text_input('Ticker (Yahoo Finance)', value='AAPL').upper()
    start_date=st.date_input('Start Date', value=pd.to_datetime('2019-01-01'))
    end_date=st.date_input('End Date', value=pd.to_datetime('2025-10-10'))
with col2:
    seq_len=st.number_input('Sequence Length (time steps)', min_value=10, max_value=200, value=60)
    n_units=st.number_input('LSTM units per layer', min_value=8, max_value=512, value=50)
    dropout=st.number_input('Dropout (0-0.5)', min_value=0.0, max_value=0.5, value=0.2, step=0.05)
st.markdown('---')

col_a, col_b, col_c=st.columns(3)
with col_a:
    if st.button('Download and show data'):
        try:
            df=download_data(ticker, str(start_date), str(end_date))
            st.success(f'Downloaded {len(df)} rows for {ticker} successfully!')
            st.dataframe(df.tail(10))
            st.line_chart((df['close']))
        except Exception as e:
            st.error(f'Error found: {e}')
with col_b:
    if st.button('Train LSTM (May take some time)'):
        try:
            df=download_data(ticker, str(start_date), str(end_date))
            st.info('Preparing data...')
            scaler=MinMaxScaler()
            scaled=scaler.fit_transform(df[['close']].values)
            save_scaler(scaler, ticker)
            train_size=int(len(scaled)*0.8)
            train_data=scaled[:train_size]
            test_data=scaled[train_size-seq_len:]
            X_train, y_train=create_sequences(train_data, seq_len)
            X_test, y_test=create_sequences(test_data, seq_len)
            st.write(f'Training samples: {X_train.shape[0]}, validation samples: {X_test.shape[0]}')
            model=build_lstm(seq_len=seq_len, n_units=int(n_units), dropout=float(dropout))
            es=EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1)
            history=model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), callbacks=[es], verbose=0)
            save_keras_model(model, ticker)
            st.success("Model trained and saved successfully!")
            st.write('Training history [last five validation losses]')
            st.write(history.history['val_loss'][-5:])

            preds=model.predict(X_test).flatten()
            preds_rescale=scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
            y_test_rescale=scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            rmse=mean_squared_error(y_test_rescale, preds_rescale, squared=False)
            mae=mean_absolute_error(y_test_rescale, preds_rescale)
            st.write(f'RMSE: {rmse:.4f}, MAE: {mae:.4f}')
            fig, ax= plt.subplots(figsize=(10,4))
            ax.plot(y_test_rescale, label='Actual')
            ax.plot(preds_rescale, label='Predicted')
            ax.set_title(f'{ticker}-Actual vs. Predicted (Test set)')
            ax.legend()
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Training error: {e}")

with col_c:
    if st.button('Predict next n days'):
        try:
            n_days=st.number_input('Days to predict', 1, 60, 7)
            model=load_keras_model(ticker)
            scaler=load_scaler(ticker)
            if scaler==None:
                st.warning('Scaler not found, train model first')
            else:  
                df=download_data(ticker, str(start_date), str(end_date))
                last_data=df['close'].values[-seq_len:]
                scaled_last=scaler.transform(last_data)
                input_seq=scaled_last.reshape(1, seq_len, 1)
                preds=[]
                current_seq=input_seq.copy()
                for i in range(n_days):
                    p=model.predict(current_seq)[0,0]
                    preds.append(p)
                    current_seq=np.roll(current_seq, -1, access=1)
                    current_seq[0,-1,0]=p
                preds_rescale=scaler.inverse_transform(np.array(preds).reshape(-1,1)).flatten()
                st.write(f'Predicted next {n_days} days (close prices)')
                st.write(pd.Series(preds_rescale, name='predicted_close').round(2))
                fig2, ax2=plt.subplots(figsize=(10,4))
                ax2.plot(df[['close']].values[-(seq_len*2):], label='Recent actual (close)')
                last_date=df.index[-1]
                pred_dates=pd.date_range(last_date+pd.Timedelta(days=1), periods=n_days,freq='B')
                ax2.plot(range(len(df['close'].values[-(seq_len*2):]), len(df['close'].values[-(seq_len*2):])+n_days), preds_rescale, marker='o', label='Predicted')
                ax2.set_title(f'{ticker} - Future {n_days} days prediction (approx.)')
                ax2.legend()
                st.pyplot(fig2)
        except Exception as e:
            st.error(f'Prediction error: {e}')
st.markdown('---')
st.subheader('Notes and limitations')
