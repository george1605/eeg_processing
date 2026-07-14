# EEG Processing

A side project meant to learn more about the brain waves, frequencies and processing of raw EEG data. 
Used notch filter and a band filter to filter out the frequency at `~62.5 Hz` and those `> 50 Hz`. 
Computed using Welch the associated energy at each frequency and did a STFT (Short Time Fourier Transform) and output it visually in the form of a spectogram.

Performed `FastICA` to analyze independent components and calculated via Trapezoidal Integration the associated absolute energies in clear intervals corresponding to alpha, beta, theta, delta and gamma waves. 

To be done:
 - Calculate relative energies for each interval
 - Correlate the data from different channels with accelerometer data (e.g. discarding error prone frames)
 - Make approximate guesses on person's state or create predictions considering different channels and external factors