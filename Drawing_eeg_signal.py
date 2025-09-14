"""
2. Draw EEG signal and Topographical map of the brain (Fig.2)
@Author: Hui Yang, Mingwei Xu, Yushan Sun
@Time: 2025.07.10    
"""

import colorsys
import os
import mne
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Qt5Agg")
matplotlib.rcParams['svg.fonttype'] = 'none'
print(np.__version__)

plt.ion()  # if not showing figure: plt.ioff()
# adjust figure format
plt.rc('font', size=9, family='Arial', weight='normal')
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['axes.labelweight'] = 'normal'
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.titleweight'] = 'normal'
matplotlib.rcParams['axes.linewidth'] = 1.0
matplotlib.rcParams['svg.fonttype'] = 'none'

def generate_colors(n):
    colors = []
    for i in range(n):
        # Uniform distribution of hue, saturation, and brightness
        h = i / n
        s = 0.8  # Saturation
        v = 0.9  # Brightness
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append((r, g, b))
    return colors

colors = generate_colors(29)  # Generate 29 colors

from matplotlib.colors import rgb_to_hsv, hsv_to_rgb

def darken_color(color, factor=0.7):
    rgb = matplotlib.colors.to_rgb(color) 
    h, s, v = rgb_to_hsv(rgb)
    v = max(0, min(1, v * factor))
    return hsv_to_rgb((h, s, v))

# Brain region classification mapping
region_mapping = {
# Frontal lobe
    "Fp1": "Frontal", "Fp2": "Frontal", "Fpz": "Frontal",
    "F3": "Frontal", "F4": "Frontal", "F7": "Frontal", "F8": "Frontal",
    "F5": "Frontal", "F1": "Frontal", "Fz": "Frontal", "F2": "Frontal", "F6": "Frontal",
    "AF7": "Frontal", "AF3": "Frontal", "AF4": "Frontal", "AF8": "Frontal",
    "FCz": "Frontal", "FC3": "Frontal", "FC4": "Frontal", "FT7": "Frontal", "FT8": "Frontal",
    "FC5": "Frontal", "FC1": "Frontal", "FC2": "Frontal", "FC6": "Frontal",
    
    # Central lobe
    "Cz": "Central", "C3": "Central", "C4": "Central",
    "C5": "Central", "C1": "Central", "C2": "Central", "C6": "Central",
    
    # Temporal lobe
    "T3": "Temporal", "T4": "Temporal", "TP7": "Temporal", "TP8": "Temporal",
    "T7": "Temporal", "T8": "Temporal", "FT9": "Temporal", "FT10": "Temporal",
    "TP9": "Temporal", "TP10": "Temporal",
    
    # Parietal lobe
    "CP3": "Parietal", "CP4": "Parietal", "Pz": "Parietal", "P3": "Parietal", "P4": "Parietal",
    "CP5": "Parietal", "CP1": "Parietal", "CPz": "Parietal", "CP2": "Parietal", "CP6": "Parietal",
    "P5": "Parietal", "P1": "Parietal", "P2": "Parietal", "P6": "Parietal", "P8": "Parietal",'P7': 'Parietal',
    
    # Occipital lobe
    "Oz": "Occipital", "O1": "Occipital", "O2": "Occipital",
    "PO7": "Occipital", "PO3": "Occipital", "POz": "Occipital", "PO4": "Occipital", "PO8": "Occipital"
}
        

# Define brain region colors
region_colors = {
    "Frontal": "#206E9E",
    "Central": "#E47B26",
    "Temporal": "#35903A",
    "Parietal": "#BE2A2C",
    "Occipital": "#8363A1"
}
ch_color_mapping = {ch: region_colors[region] for ch, region in region_mapping.items()} 
# Sort channels by brain region
region_order = ["Frontal", "Central", "Temporal", "Parietal", "Occipital"]
sorted_channels = []
file_path='D/shaoyifu_EEGdata/Healthy_old/HO018/2025-03-03-11_46_19_counting1_eeg_raw.fif' 
raw = mne.io.read_raw_fif(file_path, preload=True) 
raw.crop(tmin=0, tmax=10)
data = raw.get_data().mean(axis=1)
data = [0] * 64  # Dummy data for topographical map (can be replaced with relative power data if needed)
total_duration = int(raw.times[-1])
if 100 > total_duration >= 10:
    tens_digit = (total_duration // 10) % 10
elif total_duration >= 100:  
    tens_digit = (total_duration // 100) % 10 * 10
else:
    tens_digit = total_duration
# Add after loading data (i.e. after raw = mne.io.read_raw_fif(...))
print(f"EEG signal total duration: {raw.times[-1]:.2f} seconds")
for region in region_order:
    for ch in raw.ch_names:
        if region_mapping[ch] == region:
            sorted_channels.append(ch)  

fig, axs = plt.subplots(len(raw.ch_names), 1, figsize=(8 / 2.54, 10 / 2.54), sharex=True)
offset = 0
for i, (ax, ch) in enumerate(zip(axs, sorted_channels)):
    ch_data = raw.get_data(picks=raw.ch_names.index(ch)) + offset   # Get channel data and add offset
    times = raw.times
    region = region_mapping[ch] 
    # Draw channel signal
    ax.plot(times, ch_data[0], color=region_colors[region], lw=0.8, label=ch)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.text(-0.025, 0.5, ch, transform=ax.transAxes, va='center', fontsize=6)
    offset += 20e-6
    # Remove frame
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
# Add time scale line
x_min, x_max = plt.xlim()  # Calculate the position of the time scale in the figure (bottom right)
if 100 > x_max >= 10:
    max_val = (x_max // 10) % 10 * 10
elif x_max >= 100:
    max_val = (x_max // 100) % 10 * 100
else:
    max_val = x_max
y_min, y_max = plt.ylim()
scale_length = 1000 * (x_max - x_min) / (10000 * tens_digit)   # Time scale line length
print(scale_length)
scale_label = '1s'
# Determine the position and length of the scale line
scale_x_end = max_val
scale_x_start = scale_x_end - scale_length 
scale_y = y_min - (y_max - y_min) * 0.3 - 1     # Time scale line position
# Draw time scale line
plt.hlines(y=scale_y, xmin=scale_x_start, xmax=scale_x_end,
           color='black', linewidth=0.5)
# Add scale label
plt.text(scale_x_start + scale_length / 2, scale_y - (y_max - y_min) * 1.4,
         scale_label, ha='center', fontsize=4)  
plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)  # Reduce the margin around the figure
plt.savefig('../shaoyifu_EEGdata/figures/Fig2/eeg_signal.svg', dpi=300)
plt.show()



# Draw EEG Topographical map of the brain
white_cmap = LinearSegmentedColormap.from_list('white_cmap', [(1, 1, 1), (1, 1, 1)], N=256)
info1 = raw.info.copy()
for ch in info1['chs']: 
    ch['loc'][1] *= 1.1
    ch['loc'][1] -= 0.025
for ch in info1['chs']:
    ch['loc'][:] *= 1.2
fig2, ax2 = plt.subplots(1, 1, figsize=(8/2.54, 6.25/2.54))  # Create new canvas and axis
loc = mne.channels.find_layout(raw.info) 
picks = mne.pick_types(info1, eeg=True)  # Select all EEG channels
pos = mne.channels.layout._find_topomap_coords(info1, picks=picks)
# Plot Topographical map of the brain (can use relative power data if needed)
im, _ = mne.viz.plot_topomap(data, info1, sphere=(0, 0, 0, 0.125), contours=1, extrapolate='head',
                             axes=ax2, show=False, cmap=white_cmap)

sensor_colors = [region_colors[region_mapping[ch]] for ch in raw.ch_names]

ax2.scatter(
    pos[:, 0], 
    pos[:, 1], 
    s=15, 
    c=sensor_colors,
    edgecolors='white',
    linewidth=0.5,
    zorder=3
)
# Add electrode labels (adjust position by modifying the y-offset)
for i, ch in enumerate(raw.ch_names):
    ax2.text(
        pos[i, 0], 
        pos[i, 1] + 0.006,  # Adjust label position (vertical offset)
        ch, 
        fontsize=6, 
        ha='center',
        va='center'
    )                     
plt.subplots_adjust(left=0.05, right=1, top=1, bottom=0.05)  # Reduce the margin around the figure
plt.savefig('../shaoyifu_EEGdata/figures/Fig2/eeg_topographical_map.svg', dpi=300)  # Update filename
plt.show()