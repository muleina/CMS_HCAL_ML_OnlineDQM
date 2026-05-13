# CMS_HCAL_ML_OnlineDQM (GraphSTAD)
<div>
    <a href="https://indico.cern.ch/event/1078970/contributions/4833337/"><img src="https://img.shields.io/badge/Presentation-IML2025-blue" alt="GraphSTAD-DQM TALK"></a>
    <a href="https://www.mdpi.com/1424-8220/23/24/9679/pdf?version=1702544726"><img src="https://img.shields.io/badge/Paper_GraphSTAD-Sensors-green" alt="GraphSTAD-DQM- PAPER"></a>
    <a href="https://www.mdpi.com/1424-8220/25/11/3475/pdf?version=1748683611"><img src="https://img.shields.io/badge/Paper_GraphSTAD_TL-Sensors-green" alt="GraphSTAD-DQM-TL PAPER"></a>
    <a href="https://colab.research.google.com/github/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/ad_model_developement.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open AD Modeling in Colab"></a>
    <a href="https://cmshcalweb01.cern.ch/desmod"><img src="https://img.shields.io/badge/Dashboard-DESMOD-blue" alt="DESMOD Dashboard"></a>
   <a href="https://github.com/cms-sw/cmssw/pull/42212"><img src="https://img.shields.io/badge/Production-CMSSW Core-blue" alt="CMSSW"></a>
</div>

Deep learning for online-DQM-HCAL monitoring using 3D digi-occupancy maps by Mulugeta W. Asres.

- The GraphSTAD system employs CNN and GNN to learn local spatial characteristics induced by particles traversing the detector and the global behavior owing to shared backend circuit connections and housing boxes, respectively. 
It also includes LSTM networks to capture the temporal evolution of the extracted spatial features. 
- The repo is part of the DEtector System MOnitoring and Diagnostics (DESMOD) project, a collaboration between the CMS Experiment at CERN and the University of Agder, Norway.

## DEtector System MOnitoring and Diagnostics (DESMOD)
- This repo is part of the DESMOD project, a collaboration between the CMS Experiment at CERN, Switzerland, and the University of Agder, Norway.
- The DESMOD aims to develop large-scale deep learning tools for the Readout Boxes (RBXes) of the Hadron Calorimeter (HCAL). 
- The modeling includes: Spatio-Temporal Anomaly Detection, Anomaly Prediction, and Root-Cause Analysis across large high-dimensional sensor data.

![DESMOD](./docs/images/phd_desmod_method_diagram_2.png)

DESMOD-ML4DQM tools for the online-DQM to monitor the physics particle acquisition channels of the HCAL. 
- Online-DQM: provides online monitoring during data acquisition. It also generates monitoring histograms, e.g., a 3D Digi-occupancy map. 
- Offline-DQM monitoring certifies the data quality after offline processing.

 <img src="./docs/images/cms_hcal_dqm_diagram_3.jpg" alt="The CMS DQM System" width="600" height="400">

## Motivation for GraphSTAD

To detect potential abnormal channels on the digi-occupancy maps using 4D spatio-temporal modeling. 

 <img src="./docs/images/hcal_dqm_motivation.JPG" alt="hcal_dqm_motivation" width="800" height="500">


## The GraphSTAD Modeling

This repo presents GraphSTAD models, an unsupervised deep learning model, robust anomaly detection (AD) and localization to capture diverse anomalies with diverse shapes and sizes. 

GraphSTAD: Multilayered networks semi-supervised autoencoder for ML4DQM AD of the HE. 
- It combines spatial (CNN and GNN) and temporal (RNN) learning networks. Euclidean and non-Euclidean spatial characteristics of the digi-occupancy map: 
     - Conv3D: proximally arranged channels (Euclidean distance) are exposed to particle hits around their region.  
     - GCN: channels share a common backend RBX that results in a non-Euclidean spatial distance due to shared local variations of the interconnected circuits and environmental impact.


![GraphSTAD_blocks](./docs/images/GraphSTAD_blocks.jpg)

![ml4dqm_he_diagdram](./docs/images/ml4dqm_he_diagdram.jpg)


### CERN Root file to Numpy Data Conversion

The following sections provide end-to-end steps from map extraction from the CERN root file to Numpy data conversion for DQM ML development. 
Root TH3 file (generated using HcalAnalyzer) to numpy conversion for the DQM digioccupancy using the convertor script in [hcalanalyzer_root_to_numpy.py](./src/hcalanalyzer_root_to_numpy.py) 

Example:
 
    # set file path
    filepath = r"..\data\HBHE\Run355456__hehb_cut20fc__depth.root" # change path to your local path
    
    # with plots
    TH3Obj_np, run_ls_lumi_df, meta_data = rootfile_loader(filepath, depth_size=7, isrun_setting=True, isplot=True) # change depth_size according to the included number of hist3d_depthX histograms in the root file

    # or without plots, faster processing
    TH3Obj_np, run_ls_lumi_df, meta_data = rootfile_loader(filepath, depth_size=7, isrun_setting=True, isplot=False)

 
 Sample results of the CERN Root file to Numpy conversion: 
 
 <img src="./results/screenshot_Run355456__hehb_cut20fc__depth.png" alt="Extracted number of events per lumisection" width="600" height="300">
 <img src="./results/NumEvents_Run355456__hehb_cut20fc__depth.png" alt="Extracted number of events per lumisection" width="600" height="300">

### Subdetector Segmentation Map Generation from HCAL-Emap 

Generates the spatial mask [64 x 72 x 7] to select the active channels per a given subdetector w.r.t the digi-occupancy map

[HCAL Segmentation Masks Preparation](https://github.com/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/prepare_hcal_seg_subdetector_mask.ipynb)
<a href="https://colab.research.google.com/github/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/prepare_hcal_seg_subdetector_mask.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

Script: 

    # Set first the desired target subdetector in the prepare_hcal_seg_subdetector_mask.py and run the script
    python src/prepare_hcal_seg_subdetector_mask.py
    
### Dataset Preparation and Exploration

- Select the target subdetector name: `["he", "hb", "hf", "ho"]`
- Master dataset preparation: Exports list of runs from root to NumPy. This creates "`master_dataset`" directory. 
- Exploration dataset preparation: Prepare the dataset for data exploration and analysis. This creates "`explore_dataset`" directory. 
- Train and test dataset preparation: Prepare data sets for later use in ML modeling. This creates "train_dataset" and "tes_dataset" directories. 
- Data sets are stored in "/data/(main_rootfiles_dataset_dirname)/"

[Data Preparation and Exploration Notebook](https://github.com/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/prepare_and_explore_datasets.ipynb)
<a href="https://colab.research.google.com/github/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/prepare_and_explore_datasets.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>

Script: 

    # set first the desired target subdetector in the prepare_and_explore_datasets.py and run the script
    python src/prepare_and_explore_datasets.py
    
### AD Modeling 

Generates modeling data sets (from the previously prepared training and testing `Numpy` data sets) as objects of `torch.Datasets`.  
The data sets are stored in Pickle format for model training and evaluation ([model_datasets.py](./src/model_datasets.py)).

- The modeling data sets are stored in "/data/"
- AD Models architecture are in [models_spatial.py](./src/models_spatial.py) 
- The AD model generally employs an `autoencoder (VAE) with UNET style `connection through `pooling` layers of the encoder feature extraction and `unpooling` layers of the decoder map reconstruction networks.

Some of the supported models are:

    1) Non-temporal (CNN+AE, CNN+VAE, ResCNN+AE. ResCNN+VAE) and 
    2) Temporal (CNN+RNN+AE, CNN+RNN+VAE, ResCNN+RNN+AE, ResCNN+RNN+VAE, the RNN: {RNN, GRU or LSTM})
    3) Model Enhancement through  RIN and DC:
         3.1) RIN is Reversible Normalization along the iPhi axis for the reduction in map discrepancy due to variation in LHC collision settings and achievement of considerable model reconstruction accuracy.
         3.2) DC is Dimension Compression that splits the minus and plus hemisphere (ieta axis) to minimize empty sparse regions, and thus reduce model complexity (size) and enhance accuracy. 

Model training scripts are given in [model_trainer.py](./src/model_trainer.py)

Trained models are stored in `/results/(unique_dataset_name)/(model_config_based_nametag)/(unique_model_name)`

Script (Non-temporal Modeling Data sets): `4D` data `[Bxietaxiphixdepth]`, where `B` is batch size, and `ietaxiphixdepth` are the 3D dimensions of the HCAL digi-occupancy map.

    # TRAIN
    python model_datasets.py -it -s he -d ts -m 1 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_train_dataset" -td he_train_dataset_iid 
    
    # TEST
    python model_datasets.py -s he -d ts -m 1 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_test_dataset" -td he_test_dataset_iid -tr he_train_dataset_iid


Script (Temporal Modeling Data sets):  `5D` data `[BxTxietaxiphixdepth]`, where `B` is batch size, `T` is time window size, and `ietaxiphixdepth` are the 3D dimensions of the HCAL digi-occupancy map.

    # TRAIN
    python model_datasets.py -it -s he -d ts -m 5 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_train_dataset" -td he_train_dataset_ts 
    
    # TEST
    python model_datasets.py -s he -d ts -m 5 -is minmax -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -np "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data\HBHE\he_test_dataset" -td he_test_dataset_ts -tr he_train_dataset_ts


Script (Non-temporal AD Model Training):  3D CNN

    python model_trainer.py -ma CNNFNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_iid


Script (Temporal AD Model Training):  3D CNN + LSTM

     python model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


Script (Temporal + Graph AD Model Training): 3D CNN + GCN + LSTM

     python model_trainer.py -ma CNNGNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"node_edge_index_filename\":\"C:\\Users\\mulugetawa\\OneDrive - Universitetet i Agder\\CERN\\InductionProject\\CMS_HCAL_ML_OnlineDQM\\data\\HCAL_CONFIG\\he_graph_edge_array_indices_depth.npy\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts 


Script (Temporal + Graph AD + GraphSTAD_Optimizer (RIN) Model Training): RIN is Reversible Normalization along the iPhi axis for the reduction in map discrepancy due to variation in LHC collision settings and achievement of considerable model reconstruction accuracy.

     python model_trainer.py -ma CNNGNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"use_graphstad_optimizer\":\"true\", \"node_edge_index_filename\":\"C:\\Users\\mulugetawa\\OneDrive - Universitetet i Agder\\CERN\\InductionProject\\CMS_HCAL_ML_OnlineDQM\\data\\HCAL_CONFIG\\he_graph_edge_array_indices_depth.npy\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


Script (Temporal + GraphSTAD_Optimizer (RIN) AD Model Training): 
     
    python model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"use_graphstad_optimizer\":\"true\", \"subdetector_name\":\"he\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts


Script (Temporal + GraphSTAD_Optimizer (RIN + DC) AD Model Training): DC is Dimension Compression that splits the minus and plus hemisphere (ieta axis) to minimize empty sparse regions, and thus reduce model complexity (size) and enhance accuracy. 

    python model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc/HEHB -km "{\"use_graphstad_optimizer\":\"true\", \"subdetector_name\":\"he\", \"use_spatial_split\":\"true\"}" -dp "C:\Users\mulugetawa\OneDrive - Universitetet i Agder\CERN\InductionProject\CMS_HCAL_ML_OnlineDQM\data" -td HCAL_ONLINE_DQM__ZeroBias__2022__cut20fc_HEHB_he_train_dataset_ts

[AD Model Development Notebook](https://github.com/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/ad_model_developement.ipynb)
<a href="https://colab.research.google.com/github/muleina/CMS_HCAL_ML_OnlineDQM/blob/main/examples/ad_model_developement.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>


## Sample AD Results (The results for demonstration purposes only and generated from a model trained with only a few epochs)

HCAL Endcap: a) synthetically generated spatial hot channel anomaly,  b) spatial digi-occupancy map with injected anomaly
 
<img src="./results/he_digi_spatial_flag_with_channel_anomaly_synthetic.png" alt="HCAL Endcap: spatial hot channel anomaly, synthetically generated" width="400" height="400">   <img src="./results/he_digi_spatial_map_with_channel_anomaly_synthetic.png" alt="HCAL Endcap: spatial digioccupancy map with injected hot channel anomaly" width="400" height="400">  

HCAL Endcap: c) AE model reconstructed spatial digi-occupancy map,  d) AD spatial map of the anomaly scores
 
<img src="./results/he_digi_spatial_map_with_channel_anomaly_synthetic_pred.png" alt="HCAL Endcap: spatial digi-occupancy map with injected hot channel anomaly" width="400" height="400">   <img src="./results/he_digi_spatial_map_with_channel_anomaly_synthetic_score.png" alt="HCAL Endcap: spatial map of the anomaly scores" width="400" height="400"> 


## CMSSW PRODUCTION INTEGRATION

  Integration code (ONNX conversion and CMSSW Integration) can be found in [CMSSW PROD](https://github.com/muleina/CMS_HCAL_ML_OnlineDQM/tree/main/src/cmssw_prod) <a href="https://github.com/cms-sw/cmssw/pull/42212"><img src="https://img.shields.io/badge/Pull_Merged-CMSSW_Production-blue" alt="CMSSW"></a>

## BibTeX Citation

If you employ any part of the code, please kindly cite the following papers:
```
@article{asres2023graphstad,
  title={Spatio-temporal Anomaly Detection with Graph Networks for Data Quality Monitoring of the Hadron Calorimeter},
  author={Asres, Mulugeta Weldezgina and Omlin, Christian Walter and Wang, Long and Yu, David and Parygin, Pavel and Dittmann, Jay and Karapostoli, Georgia and Seidel, Markus and Venditti, Rosamaria and Lambrecht, Luka and others},
  journal={Sensors},
  volume={23},
  number={24},
  pages={9679},
  year={2023},
  publisher={MDPI}
}

@article{asres2025data,
  title={Data Quality Monitoring for the Hadron Calorimeters Using Transfer Learning for Anomaly Detection},
  author={Asres, Mulugeta Weldezgina and Omlin, Christian Walter and Wang, Long and Yu, David and Parygin, Pavel and Dittmann, Jay and others},
  journal={Sensors},
  volume={25},
  number={11},
  pages={3475},
  year={2025},
  publisher={MDPI}
}
```



