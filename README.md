# CMS_HCAL_ML_OnlineDQM (Workgroup resource sharing repository)
 Machine learning for online-DQM-HCAL monitoring using digi-occupancy maps.([Presentation](https://indico.cern.ch/event/1078970/contributions/4833337/), [Paper 1](https://www.mdpi.com/1424-8220/23/24/9679), and [Paper 2](https://arxiv.org/abs/2408.16612).

The repo is part of the DEtector System MOnitoring and Diagnostics (DESMOD) project, a collaboration between the CMS Experiment at CERN and the University of Agder, Norway.
![Schematic_view_of_the_CMS](./docs/images/Schematic_view_of_the_CMS.jpg)

The DESMOD aims to develop ML tools for the Hadron Calorimeter (HCAL)-Readout Boxes (RBXes). 
The modeling includes Anomaly Detection, Anomaly Prediction, and Root-Cause Analysis across large high-dimensional sensor data sets.

![DESMOD](./docs/images/phd_desmod_method_diagram_2.png)


DESMOD-ML4DQM tools for the online-DQM to monitor the physics particle acquisition channels of the HCAL. 
- online-DQM: provides online monitoring during data acquisition. It also generates monitoring histograms, e.g., a digi-occupancy map. 
- Offline-DQM monitoring certifies the data quality after offline processing. 
![The CMS DQM System](./docs/images/cms_hcal_dqm_diagram_3.jpg)


## Motivation for ML4DQM-HCAL

![hcal_dqm_motivation](./docs/images/hcal_dqm_motivation.JPG)

Potential abnormal channels can be spotted from the digi-occupancy maps. 

## The GraphSTAD Model: 

This repo presents GraphSTAD, unsupervised deep learning model: robust anomaly detection (AD) and localization to capture diverse anomalies in different shapes and sizes. 

GraphSTAD: Multilayered networks semi-supervised autoencoder for ML4DQM AD of the HE. 
- It combines spatial (CNN and GNN) and temporal (RNN) learning networks. Euclidean and non-Euclidean spatial characteristics of the digi-occupancy map: 
     - Conv3D: proximally arranged channels (Euclidean distance) are exposed to particle hits around their region.  
     - GCN: channels share a common backend RBX that results in a non-Euclidean spatial distance due to shared local variations of the interconnected circuits and environmental impact.


![GraphSTAD_blocks](./docs/images/GraphSTAD_blocks.jpg)

![ml4dqm_he_diagdram](./docs/images/ml4dqm_he_diagdram.jpg)

The following sections provide end-to-end steps from map extraction from the root file to AD model testing and validation using GrapSTAD and its variants. 

 ## Root TH3 file (generated using HcalAnalyzer) to numpy conversion for the ML HCAL DQM Digioccupancy  
 
The convertor script is in ![hcalanalyzer_root_to_numpy.py](./src/hcalanalyzer_root_to_numpy.py) 

Example:
 
    # set file path
    filepath = r"..\data\HBHE\Run355456__hehb_cut20fc__depth.root" # change path to your local path
    
    # with plots
    TH3Obj_np, run_ls_lumi_df, meta_data = rootfile_loader(filepath, depth_size=7, isrun_setting=True, isplot=True) # change depth_size according to the included number of hist3d_depthX histograms in the root file

    # or without plots, faster processing
    TH3Obj_np, run_ls_lumi_df, meta_data = rootfile_loader(filepath, depth_size=7, isrun_setting=True, isplot=False)

### Conversion results: 

![Extracted digi-occupancy histogram maps per depth](./results/screenshot_Run355456__hehb_cut20fc__depth.png)
![Extracted number of events per lumisection](./results/NumEvents_Run355456__hehb_cut20fc__depth.png)

## Subdetector Segmentation Map Generation from HCAL-Emap 
Generates the spatial mask [64 x 72 x 7] to select the active channels per a given subdetector w.r.t to digi-occupancy map

Notebook: prepare_hcal_seg_subdetector_mask
![prepare_hcal_seg_subdetector_mask notebook](./examples/prepare_hcal_seg_subdetector_mask.ipynb)

Script: 

    # Set first the desired target subdetector in the prepare_hcal_seg_subdetector_mask.py and run the script
    python src/prepare_hcal_seg_subdetector_mask.py
    
## Dataset Preparation and Exploration

Select the target subdetector name: ["he", "hb", "hf", "ho"]

Master dataset preparation: Exports list of runs from root to NumPy. This creates "master_dataset" directory. 

Exploration dataset preparation: Prepare the dataset for data exploration and analysis. This creates "explore_dataset" directory. 

Train and test dataset preparation: Prepare data sets for later use in ML modeling. This creates "train_dataset" and "tes_dataset" directories. 

Data sets are stored in "/data/(main_rootfiles_dataset_dirname)/"

Notebook: prepare_and_explore_datasets
![prepare_and_explore_datasets notebook](./examples/prepare_and_explore_datasets.ipynb)

Script: 

    # set first the desired target subdetector in the prepare_and_explore_datasets.py and run the script
    python src/prepare_and_explore_datasets.py
    
## AD Modeling Development

Generates modeling data sets (from the previously prepared training and testing Numpy data sets) as objects of the torch.Datasets.  
The data sets are stored in Pickle format for model training and evaluation (![model_datasets.py](./src/model_datasets.py).

The modeling data sets models are stored in "/data/"

AD Models are designed in![models_spatial.py](./src/models_spatial.py) 

Some of the supported models are:

    1) Non-temporal (CNN+AE, CNN+VAE, ResCNN+AE. ResCNN+VAE) and 
    2) Temporal (CNN+RNN+AE, CNN+RNN+VAE, ResCNN+RNN+AE, ResCNN+RNN+VAE, the RNN: {RNN, GRU or LSTM})

Model training scripts are given in ![model_trainer.py](./src/model_trainer.py)

Trained models are stored in "/results/(unique_dataset_name)/(model_config_based_nametag)/(unique_model_name)"

Script (Non-temporal Modeling Data sets): 

    # TRAIN
    python model_datasets.py -it -s he -d ts -m 1 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_train_dataset" -td he_train_dataset_iid 
    
    # TEST
    python model_datasets.py -s he -d ts -m 1 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_test_dataset" -td he_test_dataset_iid -tr he_train_dataset_iid


Script (Temporal Modeling Data sets): 

    # TRAIN
    python model_datasets.py -it -s he -d ts -m 5 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_train_dataset" -td he_train_dataset_ts 
    
    # TEST
    python model_datasets.py -s he -d ts -m 5 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_test_dataset" -td he_test_dataset_ts -tr he_train_dataset_ts


Script (Non-temporal AD Model Training):    

    python model_trainer.py -ma CNNFNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_iid


Script (Temporal AD Model Training):    

     python model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


Script (Temporal + Graph AD Model Training):

     python model_trainer.py -ma CNNGNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"node_edge_index_filename\":\"C:\\Users\\mulugetawa\\OneDrive - Universitetet i Agder\\CERN\\InductionProject\\CMS_HCAL_ML_OnlineDQM\\data\\HCAL_CONFIG\\he_graph_edge_array_indices_depth.npy\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts 


Script (Temporal + Graph AD + GraphSTAD_Optimizer (RIN) Model Training):

     python model_trainer.py -ma CNNGNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"use_graphstad_optimizer\":\"true\", \"node_edge_index_filename\":\"C:\\Users\\mulugetawa\\OneDrive - Universitetet i Agder\\CERN\\InductionProject\\CMS_HCAL_ML_OnlineDQM\\data\\HCAL_CONFIG\\he_graph_edge_array_indices_depth.npy\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


Script (Temporal + GraphSTAD_Optimizer (RIN) AD Model Training):
     
    python model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"use_graphstad_optimizer\":\"true\", \"subdetector_name\":\"he\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


Script (Temporal + GraphSTAD_Optimizer (RIN + DC) AD Model Training): 

    python model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"use_graphstad_optimizer\":\"true\", \"subdetector_name\":\"he\", \"use_spatial_split\":\"true\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


# Notebook: ad_model_developement notebook
![ad_model_developement notebook](./examples/ad_model_developement.ipynb)

## Sample AD Results

### HCAL Endcap: spatial hot channel anomaly, synthetically generated
![HCAL Endcap: spatial hot channel anomaly, synthetically generated](./results/he_digi_spatial_flag_with_channel_anomaly_synthetic.png)

### HCAL Endcap: spatial digi-occupancy map with injected hot channel anomaly
![HCAL Endcap: spatial digioccupancy map with injected hot channel anomaly](./results/he_digi_spatial_map_with_channel_anomaly_synthetic.png)

### HCAL Endcap: reconstructed spatial digi-occupancy map
![HCAL Endcal: reconstructed spatial digi-occupancy map](./results/he_digi_spatial_map_with_channel_anomaly_synthetic_pred.png)

### HCAL Endcap: spatial map of the anomaly scores
![HCAL Endcap: spatial map of the anomaly scores](./results/he_digi_spatial_map_with_channel_anomaly_synthetic_score.png)


## CMSSW PRODUCTION INTEGRATION: 

  Check ![CMSSW PROD](https://github.com/muleina/CMS_HCAL_ML_OnlineDQM/tree/main/src/cmssw_prod)

## BibTeX Citation

If you employ any part of the code, please kindly cite the following papers:
```
@article{asres2023graphstad,
  title={Spatio-temporal anomaly detection with graph networks for data quality monitoring of the hadron calorimeter},
  author={Asres, Mulugeta Weldezgina and Omlin, Christian Walter and Wang, Long and Yu, David and Parygin, Pavel and Dittmann, Jay and Karapostoli, Georgia and Seidel, Markus and Venditti, Rosamaria and Lambrecht, Luka and others},
  journal={Sensors},
  volume={23},
  number={24},
  pages={9679},
  year={2023},
  publisher={MDPI}
}

@article{asres2024graphstadtl,
  title={Data Quality Monitoring through Transfer Learning on Anomaly Detection for the Hadron Calorimeters},
  author={Asres, Mulugeta Weldezgina and Omlin, Christian Walter and Wang, Long and Parygin, Pavel and Yu, David and Dittmann, Jay and {The CMS-HCAL Collaboration}},
  journal={arXiv preprint arXiv:2408.16612},
  year={2024}
}
```



