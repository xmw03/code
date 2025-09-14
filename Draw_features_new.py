"""
4. Conduct inter-group statistical analysis on EEG features (Relative Power + Brain Network Analysis)(Fig.4 Fig.5)
@Author: Hui Yang, Mingwei Xu, Yushan Sun
@Time: 2025.07.09
"""

import matplotlib.pyplot as plt
from statannotations.Annotator import Annotator
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import json
from collections import defaultdict
from itertools import combinations
from scipy import stats

import matplotlib
matplotlib.use("Qt5Agg")
matplotlib.rcParams['svg.fonttype'] = 'none'
plt.ion()  # if not showing figure: plt.ioff()
# adjust figure format
plt.rc('font', size=7, family='Arial', weight='normal')
matplotlib.rcParams['axes.labelsize'] = 8
matplotlib.rcParams['axes.labelweight'] = 'normal'
matplotlib.rcParams['xtick.direction'] = 'in'
matplotlib.rcParams['ytick.direction'] = 'in'
matplotlib.rcParams['axes.titlesize'] = 9
matplotlib.rcParams['axes.titleweight'] = 'normal'
matplotlib.rcParams['axes.linewidth'] = 1.0
matplotlib.rcParams['svg.fonttype'] = 'none'


def feature_barplot(task_data, task_name, feature):
    """
    Draw a bar comparison chart of specific features across different groups and frequency bands
    :param task_data: DataFrame containing all features and grouping information
    :return: fig
    :param task_name: Task name, used for the chart title
    :param feature: The feature to be plotted (e.g., relative power)
    :return: fig
    """
    bands = df['Band'].unique()  #['theta', 'alpha', 'beta', 'low gamma']   # , 'high gamma'
    # bands = ['high gamma']
    groups = task_data['Group'].unique()

    # Sensors journal is in the 2nd/3rd - tier layout.
    width_cm = 7
    height_cm = width_cm * 0.75  # Aspect ratio (adjustable)

    # Convert to inches unit used by Matplotlib
    width_inch = width_cm / 2.54
    height_inch = height_cm / 2.54

    fig, ax = plt.subplots(figsize=(width_inch, height_inch), layout='constrained')
    # fig, ax = plt.subplots(1, 1, figsize=(4.8/2.54, 4.4/2.54), layout='constrained')

    # Draw a bar chart for each group
    # colors = {
    #     "Patients": '#C44E52',
    #     "Healthy_old": "#4C72B0",
    #     "Healthy_young": "#55A868"
    # }
    colors = {
        "Patients": '#C44E52',
        "Controls": "#4C72B0",
    }
    # colors = {
    #     "Patients_old": '#C44E52',
    #     "Patients_young": '#FFAA00',
    #     "Healthy_old": "#4C72B0",
    #     "Healthy_young": "#55A868"
    # }

    sns.barplot(
        x="Band",
        y=feature,
        hue="Group",
        data=task_data,
        palette=colors,
        errwidth=0.8,    # Adjust the width of the error bars
        ax=ax,
        legend=False
    )

    # Set the chart properties
    ax.set_xlabel('Frequency Band')
    # ax.set_ylabel('Relative Power')
    ax.set_xticklabels(bands)
    # ax.legend(title=None)
    ax.spines[['right', 'top']].set_visible(False)
    ax.set_title(f"{task_name}")

    # Calculate the significant p-values between all groups
    p_values = {}  # Store the p-values of all comparisons

    # Generate all possible group pairs
    group_pairs = list(combinations(groups, 2))

    # Define the group pairs to be compared (format: ((frequency band, group 1), (frequency band, group 2)))
    pairs = []
    for band in bands:
        for group1, group2 in group_pairs:
            pairs.append(((band, group1), (band, group2)))

    # Perform significance tests for each frequency band and each group pair one by one
    for band in bands:
        for group1, group2 in group_pairs:
            # Extract two groups of data for the current frequency band
            group1_data = task_data[
                (task_data['Band'] == band) &
                (task_data['Group'] == group1)
                ][feature]

            group2_data = task_data[
                (task_data['Band'] == band) &
                (task_data['Group'] == group2)
                ][feature]

            # Normality test
            _, p1 = stats.shapiro(group1_data)
            _, p2 = stats.shapiro(group2_data)

            # Select the test method based on normality
            if p1 < 0.05 or p2 < 0.05:  # Non-normal distribution
                _, p_value = stats.mannwhitneyu(group1_data, group2_data)
            else:  # Normal distribution
                _, p_value = stats.ttest_ind(group1_data, group2_data)

            # Store the p-value
            pair_key = (band, group1, group2)
            p_values[pair_key] = p_value

# Convert p-values to asterisks
    asterisks = [
        convert_pvalue_to_asterisks(
            p_values.get(
                (pair_key[0][0], pair_key[0][1], pair_key[1][1]),
                float('nan')
            )
        )
        for pair_key in pairs
    ]

    # Add significance annotations
    annotator = Annotator(
        ax,
        pairs,
        x="Band",  # Name of x-axis variable
        y=feature,  # Name of y-axis variable
        hue="Group",  # Name of grouping variable
        data=task_data,
        order=bands,  # Order of x-axis (frequency bands)
        # hue_order=group_names  # Order of groups
    )

    # Apply annotations (using custom asterisks)
    annotator.set_custom_annotations(asterisks)
    annotator.annotate()

    plt.tight_layout()
    return fig

def convert_pvalue_to_asterisks(pvalue):
    """
    Convert p-values to asterisks
    :param pvalue: p-value
    :return: Corresponding significance symbol
    """
    if pvalue <= 0.0001:
        return "****"
    elif pvalue <= 0.001:
        return "***"
    elif pvalue <= 0.01:
        return "**"
    elif pvalue <= 0.05:
        return "*"
    return "n.s."


def feature_boxplot(task_data, task_name, feature):
    """
    Draw a boxplot comparison chart of specific features across different groups and frequency bands
    :param task_data: DataFrame containing all features and grouping information
    :param task_name: Task name, used for the chart title
    :param feature: The feature to be plotted
    :return: fig
    """

    # Get grouping information
    groups = task_data['Group'].unique().tolist()
    bands = task_data['Band'].unique()    # bands = ['theta', 'alpha', 'beta', 'low gamma', 'high gamma']

    # Create a figure
    # Sensors journal uses 2nd/3rd layout (14cm width)
    width_cm = 7
    height_cm = width_cm * 0.75  # Aspect ratio (adjustable)

    # Convert to inches unit used by Matplotlib
    width_inch = width_cm / 2.54
    height_inch = height_cm / 2.54

    fig, ax = plt.subplots(figsize=(width_inch, height_inch), layout='constrained')

    # Assign colors to each group
    # colors = {
    #     "Patients": '#C44E52',
    #     "Healthy_old": "#4C72B0",
    #     "Healthy_young": "#55A868"
    # }
    colors = {
        "Patients": '#C44E52',
        "Controls": "#4C72B0",
    }


    # Draw a boxplot
    sns.boxplot(
        data=task_data,
        x="Band",
        y=feature,
        hue="Group",
        palette=colors,
        fill=False,
        gap=.2,
        # boxprops={'edgecolor': '#333F4B', 'linewidth': 1.0},
        # whiskerprops={'color': '#333F4B', 'linewidth': 1.2},
        # capprops={'color': '#333F4B', 'linewidth': 1.2},
        # medianprops={'color': 'black', 'linewidth': 1.5},
        flierprops={
            'marker': 'o',
            'markersize': 3,
            # 'markerfacecolor': 'none',
            # 'markeredgecolor': '#7f8c8d',
            # 'alpha': 0.3
        },
        # width=0.4,
        # linewidth=0.8,
        # ax=ax
        showfliers = False,    # Do not display outliers
        legend=False
    )

    # Overlay jittered scatter points
    # sns.stripplot(
    #     data=task_data,
    #     x="Band",
    #     y=feature,
    #     hue="Group",
    #     palette=colors,
    #     jitter=0.2,
    #     size=2.5,
    #     alpha=0.25,
    #     edgecolor='none',
    #     dodge=True,
    #     ax=ax,
    #     legend=False    # Do not generate a legend for the scatter plot
    # )

    # Set title and labels
    ax.set_xlabel('Frequency Band')
    ax.spines[['right', 'top']].set_visible(False)
    # ax.legend(title=None)
    ax.set_title(f"{task_name}")

    # Calculate the significant p-values between all groups
    p_values = {}  # Store the p-values of all comparisons

    # Generate all possible group pairs
    group_pairs = list(combinations(groups, 2))

    # Define the group pairs to be compared (format: ((frequency band, group 1), (frequency band, group 2)))
    pairs = []
    for band in bands:
        for group1, group2 in group_pairs:
            pairs.append(((band, group1), (band, group2)))

    # Perform significance tests for each frequency band and each group pair one by one
    for band in bands:
        for group1, group2 in group_pairs:
            # Extract two groups of data for the current frequency band
            group1_data = task_data[
                (task_data['Band'] == band) &
                (task_data['Group'] == group1)
                ][feature]

            group2_data = task_data[
                (task_data['Band'] == band) &
                (task_data['Group'] == group2)
                ][feature]

            # Normality test
            _, p1 = stats.shapiro(group1_data)
            _, p2 = stats.shapiro(group2_data)

            # Select the test method based on normality
            if p1 < 0.05 or p2 < 0.05:  # Non-normal distribution
                _, p_value = stats.mannwhitneyu(group1_data, group2_data)
            else:  # Normal distribution
                _, p_value = stats.ttest_ind(group1_data, group2_data)

            # Store the p-value
            pair_key = (band, group1, group2)
            p_values[pair_key] = p_value

    # Convert p-values to asterisks
    asterisks = [
        convert_pvalue_to_asterisks(
            p_values.get(
                (pair_key[0][0], pair_key[0][1], pair_key[1][1]),
                float('nan')
            )
        )
        for pair_key in pairs
    ]

    # Add significance annotations
    annotator = Annotator(
        ax,
        pairs,
        x="Band",  # Name of x-axis variable
        y=feature,  # Name of y-axis variable
        hue="Group",  # Name of grouping variable
        data=task_data,
        order=bands,  # Order of x-axis (frequency bands)
        # hue_order=group_names  # Order of groups
    )

    # Apply annotations (using custom asterisks)
    annotator.set_custom_annotations(asterisks)
    annotator.annotate()
    plt.tight_layout()
    return fig


if __name__ == "__main__":
    type = ['Patients', 'Healthy_old', 'Healthy_young']
    # type = ['Patients_old', 'Patients_young', 'Healthy_old', 'Healthy_young']

    # Create a dictionary to store feature values; the first three layers are defaultdict, and the last layer is a list
    all_features = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(list)
            )
        )
    )

    ## Read the previously extracted features
    for type_i in type:
        dir_path = '../shaoyifu_EEGdata/features/clean_data/' + type_i + '/'    # '../shaoyifu_EEGdata/features/' + type_i + '/'
        folder = Path(dir_path)
        # Read all JSON files (return a dictionary: {file name: data, ...})
        all_data = {f.stem: json.load(open(f)) for f in folder.glob("*.json")}

        # Store all feature data under all groups, tasks, and frequency bands into a dictionary
        for key_all, value_all in all_data.items():
            for task_name, value_task in value_all.items():
                for band_name, band_value in value_task.items():
                    for feature_name, feature_value in band_value.items():
                        all_features[type_i][task_name][band_name][feature_name].append(feature_value)

    # Extract feature names
    group_names = list(all_features.keys())
    task_names = list(all_features[group_names[0]].keys())
    band_names = list(all_features[group_names[0]][task_names[0]].keys())
    feature_names = list(all_features[group_names[0]][task_names[0]][band_names[0]].keys())

    # Organize data into a long-format DataFrame for easy plotting
    target_channels = ['AF3', 'AF4', 'AF8', 'P3', 'P4', 'Pz', 'Fz', 'C3', 'C4', 'Cz', 'F3', 'F7', 'T7']   # Channels for calculating relative power
    rows = []  # Initialize an empty list to store all rows
    for group in all_features.keys():  # Group
        for task in all_features[group].keys():  # Task
            for band in all_features[group][task].keys():  # Frequency band
                # Get all feature data under the current frequency band
                band_data = all_features[group][task][band]
                # Number of samples (the number of samples is the same for all features)
                n_samples = len(band_data[feature_names[0]])

                # Iterate through each sample and extract all features
                for i in range(n_samples):
                    # Construct a row of data
                    row = {
                        "Group": group,
                        "Task": task,
                        "Band": band,
                    }
                    # Add all feature values
                    for feature in feature_names:
                        if feature == 'Relative power':  # Replace "Band power percentage" with "Relative power"
                            for channal_i, channal in enumerate(target_channels):
                                feature_channal = feature + ' (' + channal + ')'
                                feature1 = band_data[feature][i]
                                row[feature_channal] = feature1[channal_i]
                        else:
                            row[feature] = band_data[feature][i]

                    rows.append(row)

    df = pd.DataFrame(rows)

    # Merge healthy elderly and healthy young into one group
    group_mapping = {
        'Patients': 'Patients',
        'Healthy_old': 'Controls',
        'Healthy_young': 'Controls'
    }
    df['Group'] = df['Group'].map(group_mapping)

    # # Remove the high gamma frequency band
    # df = df[df['Band']!='high gamma']

    # Draw relative power charts and brain network topological feature comparison charts for each task
    tasks = df['Task'].unique()
    feature_network = feature_names.copy()
    feature_network.remove('Relative power')  # Names of network topological features (replace "Band power percentage" with "Relative power")

    for task in tasks:
        task_data = df[df['Task'] == task]
        # task_data = task_data[task_data['Band']=='high gamma']
        for channal_i, channal in enumerate(target_channels):
            fig1 = feature_barplot(task_data, task, feature='Relative power' + ' (' + channal + ')')   # Relative power chart
            plt.savefig('../shaoyifu_EEGdata/figures/patient-contral-clean/relative_power_4_type/' + task + channal + '.svg',
                        dpi=300)
            # plt.savefig('../shaoyifu_EEGdata/figures/patient-contral-clean/relative_power/' + task + channal + '.svg', dpi=300)
            # plt.savefig('../shaoyifu_EEGdata/figures/relative_power/' + task + '_all.svg', dpi=300)
            # plt.savefig('../shaoyifu_EEGdata/figures/patient-contral/relative_power/' + task + '.svg', dpi=300)
        # plt.show()
        for feature in feature_network:
            fig2 = feature_boxplot(task_data, task, feature)  # Brain network topological feature comparison chart
            plt.savefig('../shaoyifu_EEGdata/figures/patient-contral/network/' + task + feature + '.svg', dpi=300)
            # plt.savefig('../shaoyifu_EEGdata/figures/patient-contral-clean/network/' + task + feature + '.svg', dpi=300)

    print('a')