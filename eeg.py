# Process data about EEGs

import csv
import pandas as pd
from scipy.signal import welch, ShortTimeFFT, iirnotch, filtfilt, butter, sosfiltfilt
from scipy.signal.windows import hann
from sklearn.cluster import KMeans
from sklearn.decomposition import FastICA
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Process
from mne_connectivity import spectral_connectivity_epochs
import mne

channels = [[], [], [], []]
acc = [[], [], []]

P = { 'delta': 0, 'theta': 0, 'alpha': 0, 'beta': 0, 'gamma': 0 }
LOG_FILE = open('log.txt', 'w')
THRESHOLD = 1.2
with open('s01_ex01_s01.txt', 'r', encoding='utf-8', newline='') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        for i in range(0, 4):
            channels[i].append(float(row[i + 1]))
        for i in range(0, 3):
            acc[i].append(float(row[i + 5]))

bands = []
acc = np.asarray(acc)
channels = np.asarray(channels)

mag = np.linalg.norm(acc, axis=0)
mask = mag <= THRESHOLD

channels = channels[:, mask]
acc = acc[:, mask]
for i in range(0, 4):
    b_notch, a_notch = iirnotch(62.5, Q=20, fs=250) # max around ~62.5 - 63 [Hz]
    channels[i] = filtfilt(b_notch, a_notch, channels[i])
    sos = butter(
        4,
        [0.5, 46],
        btype="bandpass",
        fs=250,
        output="sos"
    )

    channels[i] = sosfiltfilt(sos, channels[i])
    f, Pxx = welch(
        channels[i],
        fs=250,
        nperseg=500
    )
   
    # Trapezoid Integration Method
    # And filtering by bands through intervals
    bands.append({
        "delta": np.trapz(Pxx[(f>=0.5)&(f<4)], f[(f>=0.5)&(f<4)]),
        "theta": np.trapz(Pxx[(f>=4)&(f<8)], f[(f>=4)&(f<8)]),
        "alpha": np.trapz(Pxx[(f>=8)&(f<13)], f[(f>=8)&(f<13)]),
        "beta":  np.trapz(Pxx[(f>=13)&(f<30)], f[(f>=13)&(f<30)]),
        "gamma": np.trapz(Pxx[(f>=30)&(f<80)], f[(f>=30)&(f<80)])
    })

print("Bands", file=LOG_FILE)
print(bands, file=LOG_FILE)
features = []
for x in bands:
    total = np.asarray(list(x.values())).sum()
    for k in x.keys():
        x[k] = x[k] / total
    features.append(x)

print("\nFeatures", file=LOG_FILE)
print(features, file=LOG_FILE)

def plv():
    sfreq = 250  
    ch_names = [f'EEG_{i}' for i in range(4)]
    ch_types = ['eeg'] * 4

    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
    raw = mne.io.RawArray(channels, info)

    epoch_duration = 2.0 
    events = mne.make_fixed_length_events(raw, id=1, duration=epoch_duration)

    epochs = mne.Epochs(raw, events, event_id=1, tmin=0, tmax=epoch_duration, baseline=None, preload=True)
    con = spectral_connectivity_epochs(epochs, fmin=0.5, fmax=46, method='plv', mode='cwt_morlet', cwt_freqs=np.arange(1, 46, 2))
    data = con.get_data(output='dense')

    print(data.mean(axis=2), file=LOG_FILE)

def stft():
    STFT = ShortTimeFFT(hann(256), hop=128, fs=250, scale_to='magnitude')
    Sx = STFT.stft(np.array(channels[0]))

    plt.figure(figsize=(10, 12))
    plt.pcolormesh(STFT.t(len(channels[0])), STFT.f, 10 * np.log10(np.abs(Sx) ** 2 + 1e-12), shading="gouraud")
    plt.ylabel("Frequency [Hz]")
    plt.xlabel("Time [s]")
    plt.colorbar(label="Power [dB]")
    plt.show()

def entropy():
    P = Pxx / Pxx.sum()
    entropy = -np.sum(P * np.log2(P + 1e-12))
    entropy /= np.log2(len(P)) # normalizing
    print("Entropy: ", file=LOG_FILE)
    print(entropy, file=LOG_FILE)

def kmeans(out: np.ndarray | list):
    print('K Means on ICA components', file=LOG_FILE)
    means = KMeans(n_clusters=3, random_state=42).fit(out)
    print('Cluster centers', file=LOG_FILE)
    print(means.cluster_centers_, file=LOG_FILE)

    ax = plt.figure().add_subplot(projection='3d')

    values = np.concatenate([
        np.asarray(out[:100]).ravel(),
        np.asarray(means.cluster_centers_).ravel()
    ])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    sample = out[:100]
    ax.scatter(
        sample[:, 0],
        sample[:, 1],
        sample[:, 2],
        s=10,
        alpha=0.6,
        label='ICA components'
    )

    # KMeans centroids
    ax.scatter(
        means.cluster_centers_[:, 0],
        means.cluster_centers_[:, 1],
        means.cluster_centers_[:, 2],
        s=100,
        marker='X',
        label='KMeans centroids'
    )

    ax.set_xlabel('ICA feature 1')
    ax.set_ylabel('ICA feature 2')
    ax.set_zlabel('ICA feature 3')
    ax.legend()
    plt.show()

if __name__ == '__main__':
    proc = Process(target=stft)
    proc2 = Process(target=plv)
    proc.start()
    proc2.start()
    entropy()
    ica = FastICA(n_components=3, algorithm='parallel', random_state=42)
    out = ica.fit_transform(np.array(channels).T)
    print('Fitted after FastICA algorithm', file=LOG_FILE)
    print(out.shape, file=LOG_FILE)

    print('First 50 values', file=LOG_FILE)
    print(out[0:50], file=LOG_FILE)

    print('Mixing matrix', file=LOG_FILE)
    print(ica.mixing_, file=LOG_FILE)
    proc.join()
    proc2.join()

    for i in range(out.shape[1]):
        f, Pxx = welch(out[:, i], fs=250)

        plt.figure()
        plt.semilogy(f, Pxx)
        plt.title(f"PSD of component {i}")
    
    plt.show()

    inverse = ica.inverse_transform(out)
    print('Inverse transform', file=LOG_FILE)
    print(inverse, file=LOG_FILE)

    kmeans(out)