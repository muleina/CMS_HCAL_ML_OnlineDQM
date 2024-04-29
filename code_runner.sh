#!/bin/bash

# Function to check command execution status
check_status() {
    if [ $? -ne 0 ]; then
        echo "Error executing the previous command. Exiting."
        exit 1
    fi
}

# options for scaling are minmax, max, noscaler
scale="max"
#subdetector=("hb" "he" "hf" "ho")
subdetector=("he" "hb")

python3 src/utilities.py 
check_status

python3 examples/utilities.py 
check_status

read -p "Do you want to prepare datasets? (y/n): " dataset_choice
if [[ $dataset_choice == "y" ]]; then
    echo "Starting the dataset preparation..."

    python3 src/prepare_hcal_seg_subdetector_mask.py
    check_status

    python3 src/prepare_and_explore_datasets.py
    check_status

    for sub in "${subdetector[@]}"; do
        echo "Preparing datasets for $sub."

        # non temporal TRAIN
        python3 src/model_datasets.py -it -s $sub -d iid -m 1 -is $scale -ds HBHEHFHO -np "/Users/asugu/Desktop/CMS_HCAL_ML_OnlineDQM/data/HBHEHFHO/hbhehfho_train_dataset" -td "train_dataset_iid"
        check_status
        
        # non temporal TEST
        python3 src/model_datasets.py -s $sub -d ts -m 1 -is $scale -ds HBHEHFHO -np "/Users/asugu/Desktop/CMS_HCAL_ML_OnlineDQM/data/HBHEHFHO/hbhehfho_test_dataset" -td "test_dataset_iid" -tr "train_dataset_iid"
        check_status

        # temporal TRAIN
        python3 src/model_datasets.py -it -s $sub -d ts -m 5 -is $scale -ds HBHEHFHO -np "/Users/asugu/Desktop/CMS_HCAL_ML_OnlineDQM/data/HBHEHFHO/hbhehfho_train_dataset" -td "train_dataset_ts"
        check_status

        # temporal TEST
        python3 src/model_datasets.py -s $sub -d ts -m 5 -is $scale -ds HBHEHFHO -np "/Users/asugu/Desktop/CMS_HCAL_ML_OnlineDQM/data/HBHEHFHO/hbhehfho_test_dataset" -td "test_dataset_ts" -tr "train_dataset_ts"
        check_status

    #    python3 src/synthetic_anomaly_generator.py -s $sub -ds HBHEHFHO -m 5 -df hbhehfho_test_dataset/test_data -gl 1000 -gsd 101 -tg anomaly_channel
     #   check_status
    done

elif [[ $dataset_choice == "n" ]]; then
    echo "Dataset prep skipped."
else
    echo "Invalid choice. Exiting."
fi

read -p "Do you want to train? (y/n): " train_choice

if [[ $train_choice == "y" ]]; then
    echo "Starting the training..."

    python3 src/models_spatial.py
    check_status

    for sub in "${subdetector[@]}"; do
        # non temporal
#        python3 src/model_trainer.py -ma CNNFNNAE_MultiDim_SPATIAL -ds HBHEHFHO -dp "/Users/asugu/Desktop/CMS_HCAL_ML_OnlineDQM/data" -td "HBHEHFHO/${sub}_train_dataset_iid"
  #      check_status

        # temporal
        python3 src/model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds HBHEHFHO -dp "/Users/asugu/Desktop/CMS_HCAL_ML_OnlineDQM/data" -td "HBHEHFHO/${sub}_train_dataset_ts"
        check_status
    done
elif [[ $train_choice == "n" ]]; then
    echo "Training skipped."
else
    echo "Invalid choice. Exiting."
fi
