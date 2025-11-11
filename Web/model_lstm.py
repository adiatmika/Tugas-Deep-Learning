# tugas3_lstm.py
import io
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def run_lstm_model(start_date, end_date):
    data = yf.download("^GSPC", start=start_date, end=end_date)
    close = data[['Close']]
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close)

    # Model LSTM sederhana
    model = Sequential([
        LSTM(50, return_sequences=False, input_shape=(1, 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(scaled[:-1].reshape(-1, 1, 1), scaled[1:], epochs=5, verbose=0)

    pred = model.predict(scaled[-1].reshape(1, 1, 1))
    pred_value = scaler.inverse_transform(pred)[0][0]

    result = f"Prediksi harga saham berikutnya: {pred_value:.2f}"
    table_html = data.tail().to_html(classes='table table-dark')

    return result, table_html

# --- REPLACE fetch_and_merge WITH THIS ROBUST VERSION ---
def fetch_and_merge(main_ticker, start, end, extras=None):
    """
    Fetch main_ticker and extras (GOLD, NASDAQ, SP500, RATE) from yfinance.
    Returns DataFrame with column 'main_close' plus other columns (lowercase names).
    If main ticker not available, returns empty DataFrame and a message.
    """
    mapping = {
        "GOLD": "GC=F",       # Gold futures
        "NASDAQ": "^IXIC",
        "SP500": "^GSPC",
        "FTSE": "^FTSE",
        "RATE": "^IRX",       # proxy for short rate (may be unavailable)
    }
    frames = {}
    # 1) main ticker
    try:
        df_main = yf.download(main_ticker, start=start, end=end, progress=False)
    except Exception as e:
        print("Error fetching main_ticker:", e)
        df_main = pd.DataFrame()

    if df_main.empty:
        # return empty df so caller can show friendly message
        return pd.DataFrame()

    # try common close column names in order of preference
    if 'Close' in df_main.columns:
        frames['main_close'] = df_main[['Close']].rename(columns={'Close':'main_close'})
    elif 'Adj Close' in df_main.columns:
        frames['main_close'] = df_main[['Adj Close']].rename(columns={'Adj Close':'main_close'})
    else:
        # fallback: try to find any numeric column and use it
        numeric_cols = df_main.select_dtypes(include='number').columns.tolist()
        if numeric_cols:
            frames['main_close'] = df_main[[numeric_cols[-1]]].rename(columns={numeric_cols[-1]:'main_close'})
        else:
            return pd.DataFrame()  # no usable column

    # 2) extras (gold, indices, rate)
    if extras:
        for ex in extras:
            ex_up = ex.strip().upper()
            tk = mapping.get(ex_up)
            if not tk:
                # unknown extra - skip
                continue
            try:
                df_ex = yf.download(tk, start=start, end=end, progress=False)
            except Exception as e:
                print(f"Error fetching {tk}: {e}")
                continue
            if df_ex.empty:
                # skip if no data
                continue
            # pick Close or Adj Close
            if 'Close' in df_ex.columns:
                col = df_ex[['Close']].rename(columns={'Close': ex_up.lower()})
            elif 'Adj Close' in df_ex.columns:
                col = df_ex[['Adj Close']].rename(columns={'Adj Close': ex_up.lower()})
            else:
                numeric_cols = df_ex.select_dtypes(include='number').columns.tolist()
                if numeric_cols:
                    col = df_ex[[numeric_cols[-1]]].rename(columns={numeric_cols[-1]: ex_up.lower()})
                else:
                    continue
            frames[ex_up.lower()] = col

    if not frames:
        return pd.DataFrame()

    # concat on index (date), keep intersection and forward-fill small gaps
    df_all = pd.concat(frames.values(), axis=1)
    # Flatten kolom multiindex biar mudah diakses
    df_all.columns = [col[0] if isinstance(col, tuple) else col for col in df_all.columns]
    df_all = df_all.sort_index().ffill().dropna()
    print("=== DEBUG FINAL MERGE ===")
    print("Kolom akhir:", df_all.columns.tolist())
    print(df_all.head())

    return df_all
# --- end replace ---



def prepare_sequences(df, target_col='main_close', seq_len=30):
    """
    Menghasilkan X, y, scaler_from, scaler_to, dan columns names.
    X shape -> (n_samples, seq_len, n_features)
    """
    values = df.values.astype('float32')
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    n_samples = len(scaled) - seq_len
    if n_samples <= 0:
        return None

    X = []
    y = []
    for i in range(seq_len, len(scaled)):
        X.append(scaled[i-seq_len:i, :])
        # target is column index of target_col
        target_idx = list(df.columns).index(target_col)
        y.append(scaled[i, target_idx])
    X = np.array(X)
    y = np.array(y)
    return X, y, scaler

def build_and_train_lstm(X, y, input_shape, epochs=10, verbose=0):
    model = Sequential([
        LSTM(64, return_sequences=False, input_shape=input_shape),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=epochs, batch_size=16, verbose=verbose)
    return model

def run_pipeline(start, end, main_ticker='^GSPC', extras=None, seq_len=30, epochs=10, n_steps=10):
    """
    Multi-step LSTM: mengembalikan df, list prediksi n_steps, dan pesan.
    """
    df = fetch_and_merge(main_ticker, start, end, extras=extras)
    if df.empty or len(df) < seq_len + 1:
        return df, None, "Data tidak cukup untuk prediksi."

    prepared = prepare_sequences(df, target_col='main_close', seq_len=seq_len)
    X, y, scaler = prepared

    model = build_and_train_lstm(X, y, input_shape=(X.shape[1], X.shape[2]), epochs=epochs)

    # Multi-step prediksi
    last_seq = X[-1:]  # shape (1, seq_len, n_features)
    predictions_scaled = []
    current_seq = last_seq.copy()
    target_idx = list(df.columns).index('main_close')

    for _ in range(n_steps):
        pred_scaled = model.predict(current_seq)
        predictions_scaled.append(pred_scaled[0,0])

        new_row = np.zeros((1, df.shape[1]), dtype='float32')
        new_row[0, target_idx] = pred_scaled[0,0]
        current_seq = np.append(current_seq[:,1:,:], new_row.reshape(1,1,-1), axis=1)

    # inverse transform prediksi
    inv_preds = []
    for p in predictions_scaled:
        dummy = np.zeros((1, df.shape[1]), dtype='float32')
        dummy[0, target_idx] = p
        inv = scaler.inverse_transform(dummy)
        inv_preds.append(float(inv[0, target_idx]))

    msg = f"Data berhasil digabung. Model LSTM dilatih dan menghasilkan {n_steps} prediksi berikutnya."
    return df, inv_preds, msg
