"""
3. Topographical Map of the Brain Plotting (Relative Power)(Fig.3)
@Author: Hui Yang, Mingwei Xu, Yushan Sun
@Time: 2025.07.10
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne
import matplotlib
import os
from spectral_connectivity import multitaper_connectivity, Multitaper, Connectivity
from collections import defaultdict
import networkx as nx
import json
from pathlib import Path
from mne.viz import plot_topomap

matplotlib.use("Qt5Agg")
matplotlib.rcParams['svg.fonttype'] = 'none'
print(np.__version__)

plt.ion()  # If figures are not displayed: plt.ioff()
# Adjust figure format
plt.rc('font', size=9, family='Arial', weight='normal')
matplotlib.rcParams['axes.labelsize'] = 10
matplotlib.rcParams['axes.labelweight'] = 'normal'
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'
matplotlib.rcParams['axes.titlesize'] = 11
matplotlib.rcParams['axes.titleweight'] = 'normal'
matplotlib.rcParams['axes.linewidth'] = 1.0
matplotlib.rcParams['svg.fonttype'] = 'none'

def load_and_clean_csv(csv_file):
    # Read CSV with default headers
    df = pd.read_csv(csv_file)

    # Generate new column names
    new_columns = [
        f'Column_{i}' if 'Unnamed' in str(col) else col
        for i, col in enumerate(df.columns)
    ]

    # The last two columns are missing, need to add them back
    i = len(new_columns) + 1
    new_columns.append(f'Column_{i}')
    i = i + 1
    new_columns.append(f'Column_{i}')

    # Reload with cleaned headers
    df_clean = pd.read_csv(csv_file, header=0, names=new_columns)

    return df_clean


def detect_zero_segments(data, threshold=1e-10, min_length=10):
    """
    Detect long segments of zero values in the data

    Parameters:
    data (array-like): Single-channel EEG data
    threshold (float): Threshold for considering a value as zero, default is 1e-10
    min_length (int): Minimum number of consecutive points to be considered a long zero segment, default is 10

    Returns:
    list: List of start and end indices of zero segments, formatted as [(start1, end1), (start2, end2), ...]
    """
    # Create a boolean array indicating points close to zero in the data
    zero_mask = np.abs(data) < threshold

    # Find all start and end positions of zero segments
    starts = []
    ends = []

    in_zero_segment = False
    for i in range(len(zero_mask)):
        if zero_mask[i]:
            if not in_zero_segment:
                starts.append(i)
                in_zero_segment = True
        else:
            if in_zero_segment:
                ends.append(i - 1)
                in_zero_segment = False

    # Handle the last segment if it ends with zero values
    if in_zero_segment:
        ends.append(len(zero_mask) - 1)

    # Construct list of zero segments
    zero_segments = list(zip(starts, ends))

    # Filter out segments with length greater than or equal to min_length
    long_zero_segments = [seg for seg in zero_segments if seg[1] - seg[0] + 1 >= min_length]

    return long_zero_segments

def preprocess_eeg(raw, sfreq):
    """
    Overall preprocessing for EEG data
    :param raw: Raw EEG data
    :return: Preprocessed EEG data
    """
    # 1. Bandpass filtering
    raw.filter(4, 100)  # Theta (θ), Alpha (α), Beta (β), Gamma (γ)
    raw.notch_filter(freqs=50, method='spectrum_fit', filter_length='auto')   # Remove power line interference

    # 2. Bad channel detection and interpolation
    # 2.1 Detect all-zero channels (mark as bad if no data was recorded)
    bad_channels = []
    data, times = raw.get_data(return_times=True)
    for idx, channel_data in enumerate(data):
        zero_ratio = np.mean(np.abs(channel_data) < 1e-10)
        if zero_ratio >= 0.6:  # Consider as bad channel if over 60% of data is missing
            bad_channels.append(raw.ch_names[idx])
    # 2.2 Interpolate bad channels
    if bad_channels:
        # Mark bad channels
        raw.info['bads'] = bad_channels
        # Interpolate bad channels
        raw_interpolated = raw.copy().interpolate_bads(reset_bads=True)
    else:
        raw_interpolated = raw.copy()

    # 3. Interpolate bad segments with zero values
    raw_fixed = raw_interpolated.copy()
    data1 = raw_fixed.get_data()
    # Process each channel
    for ch_idx, ch_name in enumerate(raw_fixed.ch_names):
        ch_data = data1[ch_idx]

        # Detect zero segments
        zero_segments = detect_zero_segments(ch_data)

        if zero_segments:
            # Interpolate each zero segment
            for start, end in zero_segments:
                # Create a new raw object for the zero portion and use MNE's interpolation method
                raw1 = raw_fixed.copy().crop(start / sfreq, end / sfreq)
                # Mark bad channel
                raw1.info['bads'] = [ch_name]
                # Interpolate bad channel
                raw2 = raw1.copy().interpolate_bads(reset_bads=True)
                data2 = raw2.get_data()
                ch_data[start:end + 1] = data2[ch_idx]
            data1[ch_idx] = ch_data

    raw_fixed._data = data1 * 1e-6     # Default unit in MNE is Volts; our data is in microvolts, need conversion

    # raw_fixed.plot(block=True, duration=30, n_channels=64)

    return raw_fixed

def get_event_info(eve_data, event_name, event_mark):
    """
    Parameters:
    event_data : numpy.ndarray
    event_name : List of event names
    event_mark : List of event marker codes

    Returns:
    list of dict
        List of event dictionaries containing name, mark, and index arrays
    """
    struct_event = []

    for ii in range(len(event_name)):
        eve_index = []  # Will store [start, end] pairs
        eve_name = event_name[ii]
        eve_mark = event_mark[ii]

        # Find transitions
        is_mark = (eve_data == eve_mark).astype(int)
        diff_mark = np.diff(np.concatenate(([0], is_mark, [0])))
        start_idx = np.where(diff_mark == 1)[0]
        end_idx = np.where(diff_mark == -1)[0] - 1

        # Create index pairs
        for ss in range(len(start_idx)):
            eve_index.append([start_idx[ss], end_idx[ss]])

        # Convert to numpy array if any events found
        eve_index_array = np.array(eve_index) if eve_index else np.empty((0, 2))

        # Store event info
        struct_event.append({
            'eve_name': eve_name,
            'eve_mark': eve_mark,
            'eve_index': eve_index_array
        })

    return struct_event

def find_indices_for_mark(struct_event, target_name):
    """
    Find event indices for a specific marker value from struct_event

    Parameters:
    struct_event : List of event dictionaries (from get_event_info)
    target_name: str, event name to search for

    Returns:
    numpy.ndarray: array of [start, end] indices for the target event
                   Empty array if event not found
    """
    for event in struct_event:
        if event['eve_name'] == target_name:
            return event['eve_mark'], event['eve_index']
    return np.empty((0, 2))

def find_csv(folder):
    csv_files = []
    for file in os.listdir(folder):
        if file.lower().endswith('.csv'):
            csv_files.append(file)
    return csv_files

def fc_calculate(raw, low_freq, high_freq):
    """
    Calculate functional connectivity in a specific frequency band using imaginary coherence
    :param raw: EEG data
    :param low_freq: Lower bound of the frequency band
    :param high_freq: Upper bound of the frequency band
    :return: Imaginary coherence functional connectivity matrix
    """
    raw_data = raw.get_data()
    n_trials = 1  # Total number of trials
    manual_epochs_data = raw_data.reshape(-1, raw_data.shape[0],
                                          int(raw_data.shape[1] / n_trials))  # Shape (n_trials, 64, n_samples)
    time_series = np.transpose(manual_epochs_data, (2, 0, 1))  # Shape (n_samples, n_trials, 64)
    multitaper = Multitaper(time_series, sampling_frequency=1000)
    connectivity = Connectivity.from_multitaper(multitaper, expectation_type="time_trials_tapers", blocks=1)
    fc = connectivity.imaginary_coherence()  # Method: imaginary coherence (measures phase synchronization between two signals)
    fc = np.abs(fc)
    f_range = np.where(np.logical_and(connectivity.frequencies >= low_freq, connectivity.frequencies <= high_freq))[0]  # Target frequency range
    connect = np.squeeze(np.mean(fc[f_range[0]:f_range[-1] + 1, :, :], axis=0))

    return connect

def topmap_all(raw, sfreq, struct_events):
    """
    Calculate and save frequency band relative power features corresponding to current events
    :param raw: EEG data
    :param sfreq: Sampling frequency
    :param struct_events: List containing event names, markers, and corresponding indices
    :return: Dictionary of relative power features
    """
    all_features = defaultdict(lambda: defaultdict(dict))  # Dictionary to save all features across events and frequency bands

    # Process by frequency bands
    frequency_bands = {
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30),
        'Low gamma': (30, 45),
        'High gamma': (55, 100),
    }

    ## Read data for specific events
    target_event = ['Resting task', 'Counting task 1', 'Word formation task', 'Counting task 2', 'Imaginary defecation task',
                    'Simulated defecation task', 'Imaginary anal contraction task', 'Simulated anal contraction task']
    for event_name in target_event:
        print(event_name)
        event_mark_num, eve_indices = find_indices_for_mark(struct_events, event_name)   # Read labels and position indices corresponding to current event

        for band, frequency in frequency_bands.items():
            print(band)

            # For multiple trials, average power spectral density across all trials
            if eve_indices.shape[0] > 1:
                power_trail_all = []
                for t_num in range(eve_indices.shape[0]):
                    # Read data for current trial
                    eve_indices_num = eve_indices[t_num]
                    eve_raw = raw.copy().crop(eve_indices_num[0] / sfreq, eve_indices_num[1] / sfreq)
                    psd = eve_raw.compute_psd(
                        method="welch",
                        fmin=4,
                        fmax=100,
                    )
                    # Calculate power in each frequency band
                    power = psd.get_data(fmin=frequency[0], fmax=frequency[1])  # Unit: V²/Hz
                    power_trail_all.append(np.mean(power, axis=1))
                power_trail_all = np.array(power_trail_all)
                power_mean = np.mean(power_trail_all, axis=0)

            else:
                eve_indices_num = eve_indices[0]
                # Resting state data is too long (7 minutes); take middle 2 minutes (2-4 minutes) only
                if event_name == 'Resting task':
                    eve_raw = raw.copy().crop(eve_indices_num[0] / sfreq + 120, eve_indices_num[0] / sfreq + 240)
                else:
                    eve_raw = raw.copy().crop(eve_indices_num[0] / sfreq, eve_indices_num[1] / sfreq)

                psd = eve_raw.compute_psd(
                    method="welch",
                    fmin=4,
                    fmax=100,
                )
                # Calculate power in each frequency band
                power = psd.get_data(fmin=frequency[0], fmax=frequency[1])  # Unit: V²/Hz
                power_mean = np.mean(power, axis=1)

            power_db = 10 * np.log10(power_mean / 1e-12)  # Convert to dB, 1e-12 is reference power corresponding to 1μV²

            # Save relative power for each frequency band
            all_features[event_name][band] = list(power_db)

    return all_features

def draw_topmap(task_name, relative_power_db, info, band):
    """
    Draw Topographical map of the brain for frequency band relative power
    :param task_name: Task name
    :param relative_power_db: Relative power in dB
    :param info: EEG channel information
    :param band: Frequency band name
    :return: Figure object
    """
    frequency_bands = {
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30),
        'Low gamma': (30, 45),
        'High gamma': (55, 100),
    }
    [low_freq, high_freq] = frequency_bands[band]

    # Manually adjust electrode positions
    info1 = info.copy()
    for ch in info1['chs']:
        ch['loc'][1] *= 1.1
        ch['loc'][1] -= 0.025

    # Plot Topographical map of the brain
    fig, ax = plt.subplots(1, 1, figsize=(4.5/2.54, 4.5/2.54))
    im, _ = mne.viz.plot_topomap(relative_power_db, info1, sphere=(0, 0, 0, 0.1), contours=1, outlines='head', axes=ax)
    # Adjust colorbar range
    clim = {
        'Theta': (0, 20),
        'Alpha': (0, 15),
        'Beta': (-5, 5),
        'Low gamma': (-10, 10),
        'High gamma': (-22, 22),
    }
    clim_band = clim[band]
    im.set_clim(clim_band[0], clim_band[1])  # Adjust colorbar range
    clb = fig.colorbar(ax.images[-1], ax=ax, shrink=0.61)
    clb.ax.set_title('dB')
    clb.ax.tick_params(labelsize=9)
    ax.set_title(band + ' (' + str(low_freq) + '-' + str(high_freq) + ' Hz)', fontsize=11)
    plt.rc('font', size=9, family='Arial', weight='normal')

    return fig


if __name__ == "__main__":

    type = 'Healthy_old'              #'Healthy_old'  #'Patients'   #'Healthy_young'
    dir_path = '../shaoyifu_EEGdata/' + type + '/'
    # Filter out all subfolders in the root directory
    direct_subfolders = [f for f in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, f))]

    for sub_num in range(18, len(direct_subfolders)+1):
        print(sub_num)
        # Reading a CSV file
        if type == 'Patients':
            dir_name = dir_path + 'P' + f"{sub_num:03d}" + '/'
        if type == 'Healthy_old':
            dir_name = dir_path + 'HO' + f"{sub_num:03d}" + '/'
        if type == 'Healthy_young':
            dir_name = dir_path + 'HY' + f"{sub_num:03d}" + '/'

        csv_name = find_csv(dir_name)
        csv_file = dir_name + csv_name[0]
        df = load_and_clean_csv(csv_file)
        ch_names = list(df.columns)  # Channel names from header
        print("CSV File Content:")
        print(df.head())
        print(ch_names)

        # Define the sampling rate (250 Hz)
        sfreq = 250

        # Get the total number of samples in the dataset
        num_samples = len(df)

        # Generate the time axis (assuming there is no explicit time column)
        time = np.arange(num_samples) / sfreq  # Convert sample indices to seconds

        # Select EEG channels
        eeg_channels = df.columns[0:64]  # Selecting the 64 EEG channels as an example
        eeg_array = df[eeg_channels].values.T
        eeg_ch_names = eeg_channels.values

        # Create info object
        n_channels = 64
        ch_types = ['eeg'] * n_channels
        info = mne.create_info(ch_names=list(eeg_ch_names), sfreq=sfreq, ch_types=ch_types)

        # Create Raw object
        raw = mne.io.RawArray(eeg_array, info)

        # Set montage
        montage = mne.channels.make_standard_montage('standard_1020')
        raw.set_montage(montage)

        # Preprocessing
        raw_new = preprocess_eeg(raw, sfreq)

        # Event data
        event_data = df['Event'].values
        event_name = ['No defined', 'Background', 'Prompt 1', 'Guidance', 'Prompt 2', 'Resting guidance', 'Resting task', 'Break 1',
                      'Cognitive task',
                      'Counting task 1', 'Guidance for word formation', 'Word formation task', 'Counting task 2',
                      'Guidance for imaginary defecation task', 'Imaginary defecation task',
                      'Guidance for simulated defecation task', 'Simulated defecation task', 'Break 2',
                      'Guidance for imaginary anal contraction task', 'Imaginary anal contraction task',
                      'Guidance for simulated anal contraction task', 'Simulated anal contraction task', 'End']

        event_mark = [-1, 0, 10, 2, 11, 5, 15, 4, 200, 18, 8, 19, 181, 9, 20, 7, 161, 17, 12, 21, 6, 162, -100];

        struct_events = get_event_info(event_data, event_name, event_mark)

        ## Calculate and save relative power features
        all_features = topmap_all(raw_new, sfreq, struct_events)
        filename = '../shaoyifu_EEGdata/features/relative_power_allchannel/' + type + '/' + f"{sub_num:03d}" + '.json'
        with open(filename, 'w') as f:
            json.dump(all_features, f, indent=4)

        print('a')


    ##************************************ Plot relative power Topographical maps of the brain ****************************************##
    # Channel information
    type = 'Healthy_old'  # 'Healthy_old'  #'Patients'   #'Healthy_young'
    sub_num = 1
    dir_path = '../shaoyifu_EEGdata/' + type + '/'
    if type == 'Patients':
        dir_name = dir_path + 'P' + f"{sub_num:03d}" + '/'
    if type == 'Healthy_old':
        dir_name = dir_path + 'HO' + f"{sub_num:03d}" + '/'
    if type == 'Healthy_young':
        dir_name = dir_path + 'HY' + f"{sub_num:03d}" + '/'
    csv_name = find_csv(dir_name)
    csv_file = dir_name + csv_name[0]
    df = load_and_clean_csv(csv_file)
    ch_names = list(df.columns)  # Channel names from header
    sfreq = 250
    eeg_channels = df.columns[0:64]  # Selecting the 64 EEG channels as an example
    eeg_ch_names = eeg_channels.values
    n_channels = 64
    ch_types = ['eeg'] * n_channels
    info = mne.create_info(ch_names=list(eeg_ch_names), sfreq=sfreq, ch_types=ch_types)
    # Create standard 10-20 system electrode positions
    montage = mne.channels.make_standard_montage('standard_1020')

    # Apply electrode positions to Info object
    info.set_montage(montage)

    type = ['Patients', 'Healthy_old', 'Healthy_young']

    # Create dictionary to store features, with first three levels as defaultdict and last level as list
    all_features = defaultdict(
        lambda: defaultdict(
                lambda: defaultdict(list)
        )
    )

    ## Read previously extracted features
    for type_i in type:
        dir_path = '../shaoyifu_EEGdata/features/relative_power_allchannel/' + type_i + '/'
        folder = Path(dir_path)
        # Read all JSON files (returns dictionary: {filename: data, ...})
        all_data = {f.stem: json.load(open(f)) for f in folder.glob("*.json")}

        # Store all feature data across all groups, tasks, and frequency bands in a single dictionary
        for key_all, value_all in all_data.items():
            for task_name, value_task in value_all.items():
                for band_name, band_value in value_task.items():
                    all_features[type_i][task_name][band_name].append(band_value)

        ## Plot relative power Topographical maps of the brain
        for task_name, value_task in all_features[type_i].items():
            for band_name, band_value in value_task.items():
                band_value1 = np.mean(np.array(band_value), axis=0)
                fig_topmap = draw_topmap(task_name, band_value1, info, band_name)
                plt.savefig('../shaoyifu_EEGdata/figures/relative_power/' + type_i + '/topmap_' + task_name + '_' + band_name + '.png', dpi=300)

        print('a')