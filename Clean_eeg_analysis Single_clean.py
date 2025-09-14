"""
1. EEG Data Analysis (Frequency Band Power + Brain Network Analysis)
@Author: Hui Yang, Mingwei Xu, Yushan Sun
@Time: 2025.07.07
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
    df = pd.read_csv(csv_file)  # Load CSV data into a DataFrame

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

def find_indices_for_mark(raw, sfreq, target_name):
    """
    Find event indices for a specific marker value from annotations

    Parameters:
    raw : mne.io.Raw
        Raw EEG data containing annotations
    sfreq : float
        Sampling frequency
    target_name : str
        Event name to search for

    Returns:
    numpy.ndarray: array of [start, end] indices for the target event
                   Empty array if event not found
    """
    # Read all events contained in the EEG data
    annotations = raw.annotations

    # Find indices of all target events
    target_indices = [i for i, desc in enumerate(annotations.description)
                      if desc == target_name]

    # Indices of target event occurrences
    eve_index = []
    for i in range(len(target_indices)):
        start_i = annotations.onset[target_indices[i]] * sfreq
        if target_indices[i] == (annotations.onset.shape[0] - 1):   # If it's the last event
            end_i = raw.get_data().shape[1] - 1
        else:
            end_i = annotations.onset[target_indices[i] + 1]  * sfreq - 1
        eve_index.append([start_i, end_i])

    eve_index = np.array(eve_index)

    return eve_index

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
    multitaper = Multitaper(time_series, n_fft_samples=1024, sampling_frequency=250)
    connectivity = Connectivity.from_multitaper(multitaper, expectation_type="time_trials_tapers", blocks=1)
    fc = connectivity.imaginary_coherence()  # Method: imaginary coherence (measures phase synchronization between two signals)
    fc = np.abs(fc)
    f_range = np.where(np.logical_and(connectivity.frequencies >= low_freq, connectivity.frequencies <= high_freq))[0]
    connect = np.squeeze(np.mean(fc[f_range[0]:f_range[-1] + 1, :, :], axis=0))

    return connect

def features_calculate(raw, sfreq, target_channels=None):
    """
    Calculate and save frequency band relative power features and brain network features corresponding to current events
    :param raw: EEG data
    :param sfreq: Sampling frequency
    :param target_channels: List of specified channel names for calculation; if None, calculate for all channels
    :return: Dictionary containing all features
    """
    all_features = defaultdict(lambda: defaultdict(dict))  # Dictionary to save all features across events and frequency bands

    # Process by frequency bands
    frequency_bands = {
        'Delta': (0.5, 4),
        'Theta': (4, 8),
        'Alpha': (8, 13),
        'Beta': (13, 30),
        'Gamma': (30, 45)
    }

    ## Read data for specific events
    target_event = ['Resting task', 'Counting task 1', 'Word formation task', 'Counting task 2', 'Imaginary defecation task',
                    'Simulated defecation task', 'Imaginary anal contraction task', 'Simulated anal contraction task']
    for event_name in target_event:
        print(event_name)
        eve_indices = find_indices_for_mark(raw, sfreq, event_name)   # Read indices corresponding to current event

        # For multiple trials, calculate mean features across trials
        trail_num = eve_indices.shape[0]

        for band, frequency in frequency_bands.items():
            print(band)
            relative_power = np.zeros((len(target_channels)))  # Relative power of current frequency band
            Eglo = 0  # Global efficiency
            Eloc = 0  # Average local efficiency
            Density = 0  # Network density
            Ave_clustering = 0  # Average clustering coefficient
            # Ave_pathlen = 0  # Average path length
            Ave_degree = 0  # Average degree
            diameter = 0  # Diameter of maximum spanning tree
            ecc_mean = 0
            leaf_num = 0  # Number of leaf nodes
            tree_hie = 0

            for t_num in range(trail_num):
                # Read data for current trial
                eve_indices_num = eve_indices[t_num]
                # Resting state data is too long; take first 2 minutes at most
                if event_name == 'Resting task':
                    eve_raw = raw.copy().crop(eve_indices_num[0] / sfreq, min(eve_indices_num[0] / sfreq + 120, eve_indices_num[1] / sfreq))
                else:
                    eve_raw = raw.copy().crop(eve_indices_num[0] / sfreq, eve_indices_num[1] / sfreq)

                # Calculate relative power of current frequency band (using specified channels)
                relative_power += calc_relative_power(eve_raw, frequency[0], frequency[1], target_channels)

                # Calculate functional connectivity (imaginary coherence)
                fc = fc_calculate(eve_raw, frequency[0], frequency[1])

                # Calculate brain network topological features
                # Reference: Altered intrinsic functional brain architecture in patients with functional constipation: a surface-based network study
                nonzero_values = fc[fc != 0]  # Extract non-zero values from the matrix
                sorted_nonzero = np.sort(nonzero_values)[::-1]  # Sort non-zero values in descending order
                threshold = sorted_nonzero[round(len(sorted_nonzero) * 0.15) - 1]  # Threshold to retain top 15% strong connections; remove other connections
                adj_matrix = np.where(fc < threshold, 0, fc)  # Eglo and Eloc cannot be calculated for fully connected graphs; weak connections must be removed first
                G1 = nx.from_numpy_array(adj_matrix)  # Construct graph
                Eglo += nx.global_efficiency(G1)  # Global efficiency
                Eloc += nx.local_efficiency(G1)  # Average local efficiency
                # Density += nx.density(G1)  # Network density
                Ave_clustering += nx.average_clustering(G1)  # Average clustering coefficient
                # Ave_pathlen += nx.average_shortest_path_length(G1)  # Average path length
                # Ave_degree += sum(dict(G1.degree()).values()) / G1.number_of_nodes()  # Average degree

                # Calculate maximum spanning tree features
                G2 = nx.from_numpy_array(fc)  # Maximum spanning tree requires fully connected graph; use fc directly
                MST = nx.maximum_spanning_tree(G2, weight='weight')
                diameter += nx.diameter(MST)  # Diameter of maximum spanning tree
                ecc = nx.eccentricity(MST)  # Eccentricity of each node in MST (length of longest path from a node to all other nodes)
                ecc_mean += sum(ecc.values()) / len(ecc)
                leaf_nodes = [x for x in MST.nodes() if MST.degree(x) == 1]  # Identify all leaf nodes in MST (nodes with degree 1)
                leaf_num += len(leaf_nodes)  # Number of leaf nodes
                bet_cen = nx.betweenness_centrality(
                    MST)  # Calculate betweenness centrality of each node in MST (importance of a node in all shortest paths)
                tree_hie += len(leaf_nodes) / (2 * 28 * max(bet_cen.values()))

            # Save features
            relative_power_mean = relative_power / trail_num
            all_features[event_name][band] = {
                'Relative power': relative_power_mean.tolist(),
                'Global Efficiency': Eglo / trail_num,
                'Local Efficiency': Eloc / trail_num,
                # 'Density': Density / trail_num,
                'Average Clustering Coefficient': Ave_clustering / trail_num,
                # 'Average Path Length': Ave_pathlen / trail_num,
                # 'Average Degree': Ave_degree / trail_num,
                'Diameter': diameter / trail_num,
                'Eccentricity': ecc_mean / trail_num,
                'Leaf number': leaf_num / trail_num,
                'Tree hierarchy': tree_hie / trail_num
            }

    return all_features

def calc_relative_power(raw, low_freq, high_freq, target_channels=None):
    """
    Calculate relative power of specified channels in a specific frequency band
    :param raw: EEG signal
    :param low_freq: Lower bound of current frequency band
    :param high_freq: Upper bound of current frequency band
    :param target_channels: List of specified channel names for calculation; if None, calculate for all channels
    :return: Relative power of current frequency band (ratio to total power)
    """
    psd = raw.compute_psd(
        method="welch",
        fmin=0.5,
        fmax=45,
    )

    # If target channels are specified, select data for these channels only
    if target_channels:
        # Check if channel names exist
        available_channels = raw.ch_names
        invalid_channels = [ch for ch in target_channels if ch not in available_channels]
        if invalid_channels:
            print(f"Warning: Specified channels {invalid_channels} do not exist and will be ignored")

        # Get valid channels for calculation
        valid_channels = [ch for ch in target_channels if ch in available_channels]
        if not valid_channels:
            print("Error: No valid channels for calculation!")
            return 0

        # Select PSD data for specified channels
        ch_indices = [available_channels.index(ch) for ch in valid_channels]
        psd_data = psd.get_data()[ch_indices]
    else:
        # Use all channels when no specific channels are specified
        psd_data = psd.get_data()

    # Calculate power in specified frequency band
    freq_mask = np.logical_and(psd.freqs >= low_freq, psd.freqs <= high_freq)
    band_power = np.sum(psd_data[:, freq_mask], axis = 1)

    # Calculate total power
    total_power = np.sum(psd_data[:, :], axis = 1)

    # Calculate relative power
    relative_power = band_power / total_power

    relative_power = np.array(relative_power)

    return relative_power


if __name__ == "__main__":
    type = 'Healthy_young'  # 'Healthy_old'  #'Patients'   #'Healthy_young'
    # sub_num = 1
    dir_path = '../shaoyifu_EEGdata/clean_data/' + type + '/'
    set_files = [f for f in os.listdir(dir_path) if f.lower().endswith('.set')]    # Find all .set files

    # Read preprocessed data
    for file in set_files:

        # Skip if feature file already exists
        if os.path.exists(os.path.join('../shaoyifu_EEGdata/features/clean_data/' + type + '/', file.rsplit(".", 1)[0] + '.json')):
            continue

        print(file)
        raw = mne.io.read_raw_eeglab(dir_path + file, preload=True)

        ## Rename the two counting tasks in events by their occurrence order (for easier distinction later)
        # Get original annotations
        annotations = raw.annotations

        # Find indices of all target events
        target_indices = [i for i, desc in enumerate(annotations.description) if desc == 'Counting task']

        if len(target_indices) == 0:
            print(f"Warning: Event 'Counting task' not found")

        # Generate list of new event names
        new_names = [f"Counting task {i + 1}" for i in range(len(target_indices))]

        # Modify annotations
        new_descriptions = list(annotations.description)
        for i, idx in enumerate(target_indices):
            new_descriptions[idx] = new_names[i]

        # Create new annotations object
        new_annotations = mne.Annotations(
            onset=annotations.onset,
            duration=annotations.duration,
            description=new_descriptions,
            orig_time=annotations.orig_time
        )

        # Apply new annotations
        raw.set_annotations(new_annotations)

        ## Calculate and save features
        # Specify channels to analyze (modify as needed)
        target_channels = ['AF3', 'AF4', 'AF8', 'P3', 'P4', 'Pz', 'Fz', 'C3', 'C4', 'Cz', 'F3', 'F7', 'T7']
        sfreq = raw.info['sfreq']
        all_features = features_calculate(raw, sfreq, target_channels)
        filename = '../shaoyifu_EEGdata/features/clean_data/network_15%/' + type + '/' + file.rsplit(".", 1)[0] + '.json'
        with open(filename, 'w') as f:
            json.dump(all_features, f, indent=4)