# Enhancing BCI Decoding with Phase-Constrained Data Augmentation
We introduce PPER (Point-Position Equivalent Reconstruction), an innovative time-series data augmentation technique that facilitates the reconstruction of SSVEP components from a solitary EEG trial, leveraging phase-constrained random swapping. Furthermore, we present a streamlined recognition framework that seamlessly integrates PPER with cutting-edge algorithms, including eTRCA (Nakanishi et al., 2018) and TDCA (Liu et al., 2021), to significantly enhance the decoding performance of SSVEP signals.

## Installation
1. Create an environment with Python version 3.10 or higher
```bash
conda create -n env_name python=3.10
```
2. Install pip package
```bash
pip install -r requirements.txt
```

## Dataset
The proposed method is evaluated using two publicly available datasets: the Benchmark dataset (Wang et al., 2016) and the BETA dataset (Liu et al., 2020). 
The dataset download website can be accessed at the following link:  
[https://bci.med.tsinghua.edu.cn/download.html](https://bci.med.tsinghua.edu.cn/download.html)  
Once you have successfully downloaded the datasets, kindly place them in the designated file directory provided below.

## Usage
The application code for EEG data processing, analysis, and visualization, including preprocessing, generation of Topographical map of the brain, EEG signal graphs with brain region classification, extraction of relative power of frequency bands and brain network topological features across different tasks and frequency bands, and statistical analysis with annotated plots, along with result saving:
1. Python file: 
 Clean_eeg_analysis Single_clean.py,
- Read preprocessed EEG data, calculate the relative power of each specified channel for different frequency bands and brain network topological features (such as global efficiency, clustering coefficient, etc.) for different task events and EEG frequency bands (Delta, Theta, etc.), and save them.
```bash
python Clean_eeg_analysis Single_clean.py
```
2. Python file: 
Drawing_eeg_signal.py
- Read EEG data, plot EEG signal graphs and Topographical maps of the brain with electrode positions and brain region color markers classified by brain regions, and save these two graphs.
```bash
python Drawing_eeg_signal.py
```
3. Python file: 
Draw_topmap.py
-  Read and preprocess EEG data, extract relative power features of different task events in various EEG frequency bands (Delta, Theta, etc.), and then plot and save the corresponding Topographical maps of the brain.
```bash
python Draw_topmap.py
```
4. Python file: 
Draw_features_new.py
-   Reads EEG feature data, merges healthy elderly individuals and healthy young adults into a control group, then conducts inter-group statistical analyses on the relative power of frequency bands of specific channels and brain network topological features under each task, and plots and saves bar charts and box plots with significance annotations.
```bash
python Draw_features_new.py
```


## Directory
```text
│  Clean_eeg_analysis Single_clean.py,
│  Draw_topmap.py
│  Drawing_eeg_signal.py
│  Draw_features_new.py
│  requirements.txt
│  
├─data 
│  └─Benchmark
│      ├─dataset
│      │      S01.mat
│      │      S02.mat
│      │      ...
│      │      S35.mat     
│  └─BETA
│      ├─dataset
│      │      S1.mat
│      │      S2.mat
│      │      ...
│      │      S70.mat
```

  

